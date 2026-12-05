"""Run the frozen gesture classifier as a local-only Gradio app."""

import argparse
import asyncio
from contextlib import closing, contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .inference import (
    DEFAULT_BUNDLE, LIMITATIONS, MAX_IMAGE_BYTES, BundleError, ImageInputError, PredictionError, load_predictor,
)
from .artifacts import REPOSITORY


TITLE = "Rock, Paper, Scissors"
EMPTY_STATUS = "Choose a PNG, JPG, or JPEG still image."
CSS = """
.gradio-container { max-width: 1050px !important; margin-inline: auto !important; }
#rps-header h1 { font-size: clamp(1.65rem, 4vw, 2.75rem); letter-spacing: -0.04em; }
#rps-header { padding: 1rem 0 0.65rem; }
#rps-panels { align-items: stretch; }
#rps-panels > .gradio-column { min-width: min(100%, 300px); }
#rps-note { padding-top: 0.4rem; }
"""


@dataclass
class _Session:
    """Hold just the selected path and revision for this browser session."""

    path: str | None = None
    revision: int = 0
    predicting: bool = False

    def select(self, path):
        self.path = path
        self.revision += 1
        self.predicting = False
        return self.revision

    def allows(self, path):
        # API callers can send a file without producing a browser upload event.
        return self.revision == 0 or self.path == path


def _uploaded_file(path, upload_root):
    if path is None:
        raise ImageInputError(EMPTY_STATUS)
    message = "Upload the image using the file picker."
    candidate = Path(path)
    if not candidate.is_absolute() or not candidate.is_relative_to(upload_root):
        raise ImageInputError(message)
    resolved = candidate.resolve()
    if upload_root not in resolved.parents:
        raise ImageInputError(message)
    return resolved


def build_app(predictor, upload_root):
    import gradio as gr

    upload_root = Path(upload_root).resolve()

    async def show_upload(path, session):
        revision = session.select(path)
        yield None, None, None, "Preparing preview…", None, gr.update(interactive=False)
        try:
            preview = await asyncio.to_thread(predictor.preview_path, _uploaded_file(path, upload_root))
        except (ImageInputError, OSError) as error:
            if revision == session.revision and not session.predicting:
                yield None, None, None, str(error), None, gr.update(interactive=False)
            return
        if revision == session.revision:
            message = gr.skip() if session.predicting else "Ready to predict."
            yield preview, gr.skip(), gr.skip(), message, gr.skip(), gr.update(interactive=True)

    async def predict(path, session):
        if not session.allows(path):
            yield gr.skip(), gr.skip(), gr.skip(), gr.skip()
            return
        revision = session.revision
        session.predicting = True
        yield None, None, "Predicting…", None
        try:
            result = await asyncio.to_thread(predictor.predict_path, _uploaded_file(path, upload_root))
        except (ImageInputError, PredictionError, OSError) as error:
            if revision == session.revision:
                yield None, None, str(error), None
            return
        if revision == session.revision:
            scores = {name.capitalize(): score for name, score in result["scores"].items()}
            yield scores, f"{result['elapsed_ms']:.2f} ms", "Prediction ready.", result

    async def clear(session):
        session.select(None)
        return None, None, None, EMPTY_STATUS, None, gr.update(interactive=False)

    async def reset(session):
        return (None, *await clear(session))

    with gr.Blocks(title=TITLE, analytics_enabled=False, delete_cache=(300, 3600)) as demo:
        gr.Markdown(f"# {TITLE}\nUpload one still image of a hand gesture.", elem_id="rps-header")
        session = gr.State(_Session())
        with gr.Row(elem_id="rps-panels"):
            with gr.Column(min_width=290):
                upload = gr.File(label="Image", type="filepath", file_count="single")
                preview = gr.Image(label="Image preview", interactive=False, type="pil", format="png", height=260)
                with gr.Row():
                    predict_button = gr.Button("Predict", variant="primary", interactive=False)
                    reset_button = gr.Button("Reset")
            with gr.Column(min_width=290):
                scores = gr.Label(label="Predicted gesture and scores", num_top_classes=3)
                elapsed = gr.Textbox(label="Prediction time", interactive=False)
                status = gr.Textbox(label="Status", value=EMPTY_STATUS, interactive=False)
        gr.Markdown("PNG, JPG or JPEG · Up to 10 MiB and 24 megapixels.\n\n" + LIMITATIONS, elem_id="rps-note")
        raw_result = gr.JSON(visible=False)
        displays = [preview, scores, elapsed, status, raw_result, predict_button]
        predict_event = predict_button.click(
            predict, [upload, session], [scores, elapsed, status, raw_result], api_name="predict",
            api_visibility="public", concurrency_limit=1, trigger_mode="once",
        )
        upload_event = upload.upload(
            show_upload, [upload, session], displays, api_visibility="private", concurrency_limit=2,
            trigger_mode="multiple", cancels=[predict_event],
        )
        pending_events = [predict_event, upload_event]
        upload.clear(clear, session, displays, api_visibility="private", queue=False, cancels=pending_events)
        reset_button.click(reset, session, [upload, *displays], api_visibility="private", queue=False,
                           cancels=pending_events)
    return demo.queue(default_concurrency_limit=1, max_size=8)


@contextmanager
def local_app(predictor):
    """Keep upload and preview files in a private per-launch cache."""
    with TemporaryDirectory(prefix="rps-demo-") as directory:
        settings = {"GRADIO_TEMP_DIR": directory, "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_ALLOWED_PATHS": ""}
        previous = {key: os.environ.get(key) for key in settings}
        os.environ.update(settings)
        try:
            with closing(build_app(predictor, directory)) as demo:
                yield demo
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def launch_local(demo, *, port=None, background=False):
    import gradio as gr

    theme = gr.themes.Soft(font=["system-ui", "sans-serif"], font_mono=["monospace"])
    return demo.launch(
        server_name="127.0.0.1", server_port=port, share=False, run_history=False, enable_monitoring=False,
        max_file_size=MAX_IMAGE_BYTES, footer_links=[], quiet=background, prevent_thread_lock=background,
        blocked_paths=[str(REPOSITORY / "data"), str(REPOSITORY / "artifacts")], theme=theme, css=CSS,
        ssr_mode=False, pwa=False, mcp_server=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Path to the verified baseline export ZIP")
    args = parser.parse_args()
    try:
        predictor = load_predictor(args.bundle)
        with local_app(predictor) as demo:
            launch_local(demo, port=args.port)
    except ImportError:
        parser.exit(1, "Error: The Gradio UI dependencies are unavailable. See the Phase 10 setup in README.md.\n")
    except (BundleError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
