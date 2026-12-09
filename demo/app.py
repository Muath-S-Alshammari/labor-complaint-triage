"""Gradio demo of the AraBERT complaint triage models, on a ZeroGPU Space.

The models run on the CPU, never in a @spaces.GPU call: ZeroGPU charges every GPU call to the
visitor's daily quota, and a visitor without an account runs out after a few classifications.

The Space loads the models from the Hub at pinned revisions. Local run with the local models:
MODELS_DIR=models uv run --group serve --group demo python demo/app.py
"""

import contextlib
import html
import logging
import os
from collections.abc import Callable, Mapping

import gradio as gr

from complaint_triage.labels import GITHUB_URL, repo_id
from complaint_triage.routing import MAX_TEXT_CHARS, Decision, triage

# On a ZeroGPU Space, importing spaces sends the startup report that the platform waits for.
# It must run before torch is imported (load_predictor). Off Spaces it is not installed.
with contextlib.suppress(ImportError):
    import spaces  # noqa: F401

logger = logging.getLogger(__name__)

TITLE = "تصنيف شكاوى العمل"
SUBTITLE = "يصنّف الشكوى حسب الفئة ودرجة الاستعجال، ويحوّل الحالات غير المؤكدة إلى مراجعة بشرية."
DISCLAIMER = "Research prototype on synthetic data. Not an official HRSD system."
DISCLAIMER_AR = (
    "نموذج بحثي على بيانات مصطنعة، وليس نظامًا رسميًا لوزارة الموارد البشرية والتنمية الاجتماعية."
)
TARGET_NAMES = {"category": "الفئة", "urgency": "درجة الاستعجال"}
URGENCY_TAGS = {"عاجل": "urgent", "متوسط": "medium", "عادي": "normal"}
SAFETY_NAMES = {
    "harassment": "تحرش",
    "assault": "اعتداء",
    "threat": "تهديد",
    "injury": "إصابة",
    "fire_gas": "حريق أو غاز",
    "self_harm": "إيذاء النفس",
}
# Same commits as the root Dockerfile: the thresholds in results/selective.json hold only for
# these weights. push_space.py refuses to upload if they differ.
MODEL_REVISIONS = {
    "category": "12e0efb5151aa99ac6882bf402d1d40cfbcc945c",
    "urgency": "261f6ec4c23739f09ff4ec1ac7af340c1d1f0742",
}
MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
SAMPLES = {
    "راتب متأخر": (
        "أعمل محاسبًا في شركة مقاولات منذ ثلاث سنوات، ولم يُصرف راتبي عن الشهرين الأخيرين،"
        " وكلما راجعت الإدارة قالوا لي انتظر إلى نهاية الشهر القادم."
    ),
    "سلامة الموقع": (
        "المشرف يخلينا نشتغل فوق السقالات بدون حزام أمان، وأمس طاح واحد من العمال وانكسرت رجله،"
        " والحين يهددنا بالفصل لو أحد اشتكى."
    ),
    "إجازة سنوية": (
        "انا طباخ في مطعم من سنتين، طلبت اجازة سنوية اروح بلدي بس المدير يقول ما في احد بدالك،"
        " ابغى اعرف كم يوم اجازة حقي."
    ),
    "رسوم توظيف": (
        "قدمت على وظيفة data entry عن طريق إعلان في LinkedIn، وطلبوا مني أحول 500 ريال رسوم"
        " training قبل المقابلة. هل هذا نظامي؟"
    ),
}
GUIDANCE = (
    "اكتب نص الشكوى أو اختر أحد الأمثلة، ثم اضغط «تصنيف». ستظهر هنا الفئة ودرجة الاستعجال"
    " وثقة النموذج في كل منهما، وهل تحتاج الشكوى إلى مراجعة بشرية."
)
EMPTY_MESSAGE = "اكتب نص الشكوى أو اختر مثالا أولا."
ERROR_TITLE = "تعذّر التصنيف الآن"
ERROR_MESSAGE = "الخدمة مشغولة حاليًا، حاول بعد قليل."

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.gray,
    spacing_size=gr.themes.sizes.spacing_lg,
    font=[
        gr.themes.GoogleFont("IBM Plex Sans Arabic", weights=(400, 500, 600, 700)),
        "system-ui",
        "Segoe UI",
        "Tahoma",
        "sans-serif",
    ],
    font_mono=["ui-monospace", "Consolas", "monospace"],
).set(
    body_background_fill="#f6f7f8",
    body_background_fill_dark="#0f1113",
    # The neutral default (gray-400) is too faint for body text on the light background.
    body_text_color_subdued="#4b5563",
    body_text_color_subdued_dark="#9ca3af",
    block_background_fill="#ffffff",
    block_background_fill_dark="#181b1e",
    block_border_width="1px",
    block_border_color="#e2e5e9",
    block_border_color_dark="#2b3035",
    border_color_primary="#e2e5e9",
    border_color_primary_dark="#2b3035",
    block_radius="8px",
    container_radius="8px",
    input_radius="8px",
    button_large_radius="8px",
    button_medium_radius="8px",
    button_small_radius="8px",
    block_shadow="none",
    block_shadow_dark="none",
    block_title_text_weight="500",
    input_background_fill="#ffffff",
    input_background_fill_dark="#121517",
    input_border_color="#d1d5db",
    input_border_color_dark="#3a4047",
    input_border_color_focus="#0f766e",
    input_border_color_focus_dark="#2dd4bf",
    input_shadow="none",
    input_shadow_focus="0 0 0 3px rgba(15, 118, 110, 0.18)",
    button_primary_background_fill="#0f766e",
    button_primary_background_fill_dark="#0f766e",
    button_primary_background_fill_hover="#115e59",
    button_primary_background_fill_hover_dark="#115e59",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    button_primary_border_color="#0f766e",
    button_primary_border_color_dark="#0f766e",
    button_primary_shadow="none",
    button_primary_shadow_hover="none",
    color_accent="#0f766e",
    color_accent_soft="#f0fdfa",
    color_accent_soft_dark="#13302d",
    loader_color="#0f766e",
)

CSS = """
:root {
  --ct-accent: #0f766e;
  --ct-ok-bg: #f0fdfa; --ct-ok-border: #99f6e4; --ct-ok-text: #115e59;
  --ct-warn-bg: #fffbeb; --ct-warn-border: #fcd34d; --ct-warn-text: #92400e; --ct-warn-fill: #d97706;
  --ct-red-bg: #fef2f2; --ct-red-border: #fecaca; --ct-red-text: #991b1b;
  --ct-gray-bg: #f3f4f6; --ct-gray-border: #e5e7eb; --ct-gray-text: #374151;
  --ct-track: #e5e7eb; --ct-mark: #1f2937; --ct-notice-bg: #f9fafb;
}
.dark {
  --ct-accent: #2dd4bf;
  --ct-ok-bg: rgba(45, 212, 191, 0.10); --ct-ok-border: #134e4a; --ct-ok-text: #99f6e4;
  --ct-warn-bg: rgba(245, 158, 11, 0.10); --ct-warn-border: #78350f; --ct-warn-text: #fcd34d; --ct-warn-fill: #f59e0b;
  --ct-red-bg: rgba(239, 68, 68, 0.12); --ct-red-border: #7f1d1d; --ct-red-text: #fca5a5;
  --ct-gray-bg: #23272b; --ct-gray-border: #3a4047; --ct-gray-text: #d1d5db;
  --ct-track: #2b3035; --ct-mark: #e5e7eb; --ct-notice-bg: #15181b;
}
.gradio-container { direction: rtl; max-width: 1080px !important; margin: 0 auto !important; }
/* Gradio sets dir="ltr" on every block without an rtl option, which resets the page direction. */
.gradio-container .block[dir="ltr"] { direction: rtl; }
/* Gradio pads HTML blocks; these blocks draw their own cards and must line up with the inputs. */
.ct-html .html-container { padding: 0; }

.ct-header { padding: 12px 0 4px; }
.ct-header h1 { margin: 0 0 8px; font-size: 1.75rem; font-weight: 700; line-height: 1.4; color: var(--body-text-color); }
.ct-header p { margin: 0; font-size: 1rem; line-height: 1.8; color: var(--body-text-color-subdued); }
.ct-notice {
  display: flex; flex-wrap: wrap; gap: 2px 16px; margin-top: 16px; padding: 10px 14px;
  border: 1px solid var(--border-color-primary); border-radius: 8px;
  background: var(--ct-notice-bg); font-size: 0.875rem; line-height: 1.7; color: var(--body-text-color-subdued);
}

.ct-empty {
  padding: 32px 24px; border: 1px dashed var(--border-color-primary); border-radius: 8px;
  background: var(--block-background-fill); color: var(--body-text-color-subdued);
  font-size: 0.95rem; line-height: 1.9; text-align: center;
}
.ct-result { display: flex; flex-direction: column; gap: 16px; }
.ct-banner {
  padding: 14px 16px; border: 1px solid; border-inline-start-width: 4px; border-radius: 8px;
  line-height: 1.7;
}
.ct-banner strong { display: block; font-size: 1.05rem; font-weight: 600; }
.ct-banner span { font-size: 0.925rem; }
.ct-banner-auto { background: var(--ct-ok-bg); border-color: var(--ct-ok-border); border-inline-start-color: var(--ct-accent); color: var(--ct-ok-text); }
.ct-banner-review { background: var(--ct-warn-bg); border-color: var(--ct-warn-border); border-inline-start-color: var(--ct-warn-fill); color: var(--ct-warn-text); }
.ct-banner-error { background: var(--ct-red-bg); border-color: var(--ct-red-border); border-inline-start-color: var(--ct-red-text); color: var(--ct-red-text); }
.ct-cards { display: grid; gap: 16px; }
.ct-card {
  padding: 18px 20px; border: 1px solid var(--border-color-primary); border-radius: 8px;
  background: var(--block-background-fill);
}
.ct-card h2 { margin: 0 0 6px; font-size: 0.875rem; font-weight: 500; color: var(--body-text-color-subdued); }
.ct-label { margin: 0; min-height: 2.6rem; font-size: 1.6rem; font-weight: 700; line-height: 1.6; color: var(--body-text-color); }
.ct-tag {
  display: inline-block; padding: 0 14px; border: 1px solid; border-radius: 999px;
  font-size: 1.2rem; font-weight: 600; line-height: 2.1rem;
}
.ct-tag-urgent { background: var(--ct-red-bg); border-color: var(--ct-red-border); color: var(--ct-red-text); }
.ct-tag-medium { background: var(--ct-warn-bg); border-color: var(--ct-warn-border); color: var(--ct-warn-text); }
.ct-tag-normal { background: var(--ct-gray-bg); border-color: var(--ct-gray-border); color: var(--ct-gray-text); }
.ct-bar { position: relative; height: 8px; margin: 20px 0 10px; border-radius: 4px; background: var(--ct-track); }
.ct-fill { position: absolute; inset-block: 0; inset-inline-start: 0; border-radius: 4px; background: var(--ct-accent); }
.ct-fill-low { background: var(--ct-warn-fill); }
.ct-mark {
  position: absolute; top: -6px; bottom: -6px; width: 2px; margin-inline-start: -1px;
  border-radius: 1px; background: var(--ct-mark);
}
.ct-meta { margin: 0; font-size: 0.85rem; color: var(--body-text-color-subdued); }

.ct-footer {
  display: flex; flex-wrap: wrap; justify-content: center; gap: 8px 20px;
  padding: 8px 0 20px; font-size: 0.85rem;
}
.ct-footer a { color: var(--body-text-color-subdued); text-decoration: underline; text-underline-offset: 3px; }
.ct-footer a:hover { color: var(--ct-accent); }
"""

LAUNCH_OPTIONS = {
    "theme": THEME,
    "css": CSS,
    # Defaults to True, which saves every input in the visitor's browser.
    "run_history": False,
    # Hides Gradio's footer; the page has its own.
    "footer_links": [],
    # Spaces turn SSR on. Under SSR Gradio does not scope the custom CSS, so its own resets
    # override it (title size, borders, link styles). Overrides GRADIO_SSR_MODE.
    "ssr_mode": False,
}

PredictProba = Callable[[str], Mapping[str, Mapping[str, float]]]


def message_html(text: str) -> str:
    return f'<div class="ct-empty">{html.escape(text)}</div>'


def card_html(target: str, d: Decision, threshold: float) -> str:
    label = html.escape(d.label)
    if target == "urgency":
        label = f'<span class="ct-tag ct-tag-{URGENCY_TAGS[d.label]}">{label}</span>'
    fill = "ct-fill ct-fill-low" if d.needs_review else "ct-fill"
    # The bar is hidden from screen readers: the text below it gives the same numbers.
    return (
        '<section class="ct-card">'
        f"<h2>{TARGET_NAMES[target]}</h2>"
        f'<p class="ct-label">{label}</p>'
        '<div class="ct-bar" aria-hidden="true">'
        f'<span class="{fill}" style="width: {d.confidence * 100:.1f}%"></span>'
        f'<span class="ct-mark" style="inset-inline-start: {threshold * 100:.1f}%"></span>'
        "</div>"
        # bdi keeps "88.7%" in that order inside the RTL line, instead of "%88.7".
        f'<p class="ct-meta">الثقة <bdi dir="ltr">{d.confidence:.1%}</bdi>'
        f' · حد القبول <bdi dir="ltr">{threshold:.1%}</bdi></p>'
        "</section>"
    )


def classify(text: str, predict_proba: PredictProba, thresholds: Mapping[str, float]) -> str:
    """HTML with a routing banner and a card per target (label, confidence, threshold)."""
    if not text or not text.strip():
        return message_html(EMPTY_MESSAGE)
    if len(text) > MAX_TEXT_CHARS:
        return message_html(f"النص أطول من {MAX_TEXT_CHARS} حرف.")
    try:
        probs = predict_proba(text)
    except Exception:
        # A raised error would make Gradio show its own English error card. The traceback goes to
        # the Space logs; the complaint text does not.
        logger.exception("prediction failed")
        return (
            '<div class="ct-banner ct-banner-error" role="alert">'
            f"<strong>{ERROR_TITLE}</strong><span>{ERROR_MESSAGE}</span></div>"
        )
    result = triage(text, probs, thresholds)
    decisions = result.decisions
    if result.needs_review:
        reasons = []
        if result.safety_signals:
            names = "، ".join(SAFETY_NAMES[s] for s in result.safety_signals)
            reasons.append(f"أحيلت الشكوى إلى المراجعة لأنها تحتوي على مؤشرات سلامة: {names}.")
        low = [TARGET_NAMES[t] for t, d in decisions.items() if d.needs_review]
        if low:
            reasons.append(f"الثقة أقل من حد القبول في {' و'.join(low)}.")
        banner = (
            '<div class="ct-banner ct-banner-review" role="status">'
            "<strong>تحويل إلى مراجعة بشرية</strong>"
            f"<span>{' '.join(reasons)}</span></div>"
        )
    else:
        banner = (
            '<div class="ct-banner ct-banner-auto" role="status">'
            "<strong>توجيه تلقائي</strong>"
            "<span>الثقة أعلى من حد القبول في الفئة ودرجة الاستعجال.</span></div>"
        )
    cards = "".join(card_html(t, d, thresholds[t]) for t, d in decisions.items())
    return f'<div class="ct-result">{banner}<div class="ct-cards">{cards}</div></div>'


def build_demo(handler: Callable[[str], str]) -> gr.Blocks:
    with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
        gr.HTML(
            '<header class="ct-header">'
            f"<h1>{TITLE}</h1><p>{SUBTITLE}</p>"
            f'<div class="ct-notice" role="note"><span>{DISCLAIMER_AR}</span>'
            f'<span lang="en" dir="ltr">{DISCLAIMER}</span></div>'
            "</header>",
            apply_default_css=False,
            elem_classes="ct-html",
        )
        # In the RTL page the first column sits on the right; on narrow screens they stack.
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=320):
                text = gr.Textbox(
                    label="نص الشكوى",
                    placeholder="اكتب الشكوى هنا",
                    lines=8,
                    max_length=MAX_TEXT_CHARS,
                    rtl=True,
                )
                # Not cached: Spaces would otherwise run every example through the model.
                gr.Examples(
                    [[s] for s in SAMPLES.values()],
                    inputs=text,
                    example_labels=list(SAMPLES),
                    cache_examples=False,
                    label="أمثلة",
                )
                button = gr.Button("تصنيف", variant="primary")
            with gr.Column(scale=1, min_width=320):
                result = gr.HTML(
                    message_html(GUIDANCE), apply_default_css=False, elem_classes="ct-html"
                )
        button.click(
            handler, inputs=text, outputs=result, api_name="classify", show_progress="minimal"
        )
        gr.HTML(
            '<nav class="ct-footer">'
            f'<a href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub</a>'
            f'<a href="https://huggingface.co/{repo_id("category")}" target="_blank"'
            ' rel="noopener">نموذج الفئة</a>'
            f'<a href="https://huggingface.co/{repo_id("urgency")}" target="_blank"'
            ' rel="noopener">نموذج درجة الاستعجال</a>'
            "</nav>",
            apply_default_css=False,
            elem_classes="ct-html",
        )
    return demo


def load_predictor():
    # Imported here so that importing this module (the tests) needs neither torch nor models.
    from complaint_triage.predictor import AraBERTPredictor

    sources = None
    if "MODELS_DIR" not in os.environ:
        from huggingface_hub import snapshot_download

        sources = {
            t: snapshot_download(repo_id(t), revision=rev, allow_patterns=MODEL_FILES)
            for t, rev in MODEL_REVISIONS.items()
        }
    # Explicit: on ZeroGPU, spaces makes torch report CUDA as available outside @spaces.GPU.
    return AraBERTPredictor(sources, device="cpu")


if __name__ == "__main__":
    predictor = load_predictor()

    def handle(text: str) -> str:
        return classify(text, predictor.predict_proba, predictor.thresholds)

    build_demo(handle).launch(**LAUNCH_OPTIONS)
