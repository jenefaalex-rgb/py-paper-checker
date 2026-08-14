import os
import re
from typing import List, Tuple

import fitz  # PyMuPDF
import streamlit as st
from anthropic import Anthropic


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Faculty Pre-Review Checker",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_TITLE = "Research Paper Structural Pre-Check"

# Current Claude model preference.
# The application will first try this model and then fall back
# to another model available to the API key.
PREFERRED_MODEL = "claude-sonnet-5"

# Maximum characters sent to Claude in one request.
# This helps prevent extremely large papers from exceeding
# context/token limits.
MAX_INPUT_CHARS = 120_000


# ============================================================
# API KEY
# ============================================================

api_key = os.environ.get("ANTHROPIC_API_KEY")


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def clean_text(text: str) -> str:
    """
    Cleans extracted PDF text while preserving paragraph structure.
    """

    if not text:
        return ""

    # Normalize different newline formats
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove excessive spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Fix spaces before punctuation
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)

    # Remove repeated blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def block_is_text(block) -> bool:
    """
    PyMuPDF text blocks have block_type == 0.
    """

    return len(block) >= 7 and block[6] == 0


def get_text_blocks(page) -> List[Tuple]:
    """
    Return usable text blocks from a PDF page.

    Blocks containing very little text are removed because they
    are often page numbers, isolated symbols, or artifacts.
    """

    blocks = page.get_text("blocks")

    result = []

    for block in blocks:

        if not block_is_text(block):
            continue

        x0, y0, x1, y1, text = block[:5]

        text = clean_text(text)

        if not text:
            continue

        # Ignore tiny isolated blocks
        if len(text) < 2:
            continue

        result.append(
            (
                float(x0),
                float(y0),
                float(x1),
                float(y1),
                text,
            )
        )

    return result


def detect_columns(
    blocks: List[Tuple],
    page_width: float
) -> List[List[Tuple]]:
    """
    Detect whether the page is single-column or two-column.

    Instead of assuming the page is always two columns, this
    examines the horizontal position of text blocks.

    Returns:
        A list containing one or two columns.
    """

    if not blocks:
        return []

    # Calculate block centers
    centers = [
        ((block[0] + block[2]) / 2, block)
        for block in blocks
    ]

    left_blocks = []
    right_blocks = []

    page_center = page_width / 2

    # Estimate a reasonable gutter.
    gutter = page_width * 0.06

    for center_x, block in centers:

        x0, _, x1, _, _ = block

        # Clearly left
        if x1 < page_center + gutter:
            left_blocks.append(block)

        # Clearly right
        elif x0 > page_center - gutter:
            right_blocks.append(block)

        else:
            # Blocks crossing the center are generally full-width
            # elements such as titles, abstracts, headings, etc.
            pass

    # If one side contains very little text, treat as single column.
    total = len(blocks)

    if (
        len(left_blocks) < max(2, int(total * 0.15))
        or len(right_blocks) < max(2, int(total * 0.15))
    ):
        return [blocks]

    # Both columns should have reasonable amounts of text.
    left_chars = sum(len(b[4]) for b in left_blocks)
    right_chars = sum(len(b[4]) for b in right_blocks)

    if left_chars < 300 or right_chars < 300:
        return [blocks]

    return [left_blocks, right_blocks]


def extract_page_text(page) -> str:
    """
    Extract text from one page while preserving academic
    two-column reading order as much as possible.
    """

    blocks = get_text_blocks(page)

    if not blocks:
        return ""

    page_width = page.rect.width
    page_height = page.rect.height

    columns = detect_columns(blocks, page_width)

    # --------------------------------------------------------
    # SINGLE COLUMN
    # --------------------------------------------------------

    if len(columns) == 1:

        # Sort top-to-bottom, then left-to-right
        columns[0].sort(
            key=lambda b: (round(b[1], 1), b[0])
        )

        page_text = "\n\n".join(
            block[4] for block in columns[0]
        )

        return clean_text(page_text)

    # --------------------------------------------------------
    # TWO COLUMNS
    # --------------------------------------------------------

    left_column = sorted(
        columns[0],
        key=lambda b: (b[1], b[0])
    )

    right_column = sorted(
        columns[1],
        key=lambda b: (b[1], b[0])
    )

    # --------------------------------------------------------
    # Detect full-width blocks.
    #
    # Examples:
    #   Title
    #   Authors
    #   Abstract
    #   Keywords
    #   Section headings
    #
    # These need to appear before the columns.
    # --------------------------------------------------------

    full_width_blocks = []

    for block in blocks:

        x0, y0, x1, y1, text = block

        width = x1 - x0

        if width > page_width * 0.70:
            full_width_blocks.append(block)

    full_width_blocks = sorted(
        full_width_blocks,
        key=lambda b: (b[1], b[0])
    )

    # Remove full-width blocks from columns
    def remove_full_width(column):

        return [
            block
            for block in column
            if not any(
                block is fw
                for fw in full_width_blocks
            )
        ]

    left_column = remove_full_width(left_column)
    right_column = remove_full_width(right_column)

    ordered_blocks = []

    # Add blocks before first column content
    first_column_y = min(
        [b[1] for b in left_column + right_column],
        default=page_height
    )

    top_blocks = [
        b for b in full_width_blocks
        if b[1] < first_column_y
    ]

    ordered_blocks.extend(
        sorted(top_blocks, key=lambda b: (b[1], b[0]))
    )

    # Academic papers normally read:
    #
    # Left column top -> bottom
    # Right column top -> bottom

    ordered_blocks.extend(left_column)
    ordered_blocks.extend(right_column)

    # Add remaining full-width blocks such as
    # references or footnotes.
    remaining_full_width = [
        b for b in full_width_blocks
        if b not in top_blocks
    ]

    ordered_blocks.extend(
        sorted(
            remaining_full_width,
            key=lambda b: (b[1], b[0])
        )
    )

    page_text = "\n\n".join(
        block[4]
        for block in ordered_blocks
    )

    return clean_text(page_text)


def extract_text_from_pdf(uploaded_file):
    """
    Extract text from all pages of an uploaded PDF.

    Returns:
        (text, page_count, error)
    """

    try:

        file_bytes = uploaded_file.getvalue()

        doc = fitz.open(
            stream=file_bytes,
            filetype="pdf"
        )

        all_pages = []

        for page_number, page in enumerate(doc, start=1):

            page_text = extract_page_text(page)

            if page_text:

                all_pages.append(
                    f"\n--- PAGE {page_number} ---\n"
                    f"{page_text}"
                )

        doc.close()

        combined_text = "\n\n".join(all_pages)

        combined_text = clean_text(combined_text)

        return combined_text, len(all_pages), None

    except Exception as e:

        return "", 0, str(e)


# ============================================================
# ANTHROPIC CLIENT
# ============================================================

@st.cache_resource
def get_anthropic_client():
    """
    Creates one reusable Anthropic client for the Streamlit app.
    """

    if not api_key:
        return None

    return Anthropic(
        api_key=api_key
    )


def get_available_models(client):
    """
    Ask Anthropic which models are available to the API key.
    """

    try:

        response = client.models.list()

        return [
            model.id
            for model in response.data
        ]

    except Exception as e:

        return []


def select_model(client):
    """
    Select a suitable model.

    Preference order:
        1. claude-sonnet-5
        2. claude-sonnet-4-6
        3. claude-sonnet-4-5
        4. claude-haiku-4-5
        5. First available Claude model
    """

    available = get_available_models(client)

    if not available:
        return PREFERRED_MODEL

    preferred_models = [
        "claude-sonnet-5",
        "claude-sonnet-4-6",
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
        "claude-haiku-4-5-20251001",
    ]

    for preferred in preferred_models:

        if preferred in available:
            return preferred

    # Fallback
    sonnet_models = [
        model
        for model in available
        if "sonnet" in model.lower()
    ]

    if sonnet_models:
        return sonnet_models[0]

    return available[0]


# ============================================================
# PAPER ANALYSIS
# ============================================================

SYSTEM_PROMPT = """
You are a strict, objective Structural Compliance Inspector
for academic manuscripts.

Your sole function is to evaluate the INTERNAL STRUCTURAL
CONSISTENCY of the provided academic paper.

You must NOT evaluate:

- novelty
- originality
- journal reputation
- writing style
- grammar
- scientific importance
- whether the research is "good" or "bad"

Your task is structural compliance only.

============================================================
OPERATING RULES
============================================================

1. CLASSIFICATION FIRST

Determine the paper's actual format from its own content.

Possible formats include:

- empirical research
- experimental research
- survey/review
- systematic literature review
- theoretical paper
- framework/proposal
- case study
- simulation study
- conceptual paper
- mixed-method research

Do NOT force an empirical-paper template onto a theoretical
or conceptual paper.

------------------------------------------------------------

2. EVIDENCE BEFORE JUDGMENT

Before identifying a structural gap, look for evidence
inside the manuscript.

Where possible, quote the relevant sentence or phrase.

If evidence is insufficient, say:

"Evidence insufficient to establish a structural gap."

Do not invent missing information.

------------------------------------------------------------

3. CLAIMS VS METHODOLOGY

Check whether the methodology actually addresses the
claims made in:

- title
- abstract
- objectives
- research questions
- hypotheses

------------------------------------------------------------

4. METHODOLOGY VS RESULTS

Check whether the reported results correspond to the
methods, experiments, datasets, models, measurements,
or analyses described.

------------------------------------------------------------

5. LITERATURE VS MOTIVATION

Check whether the paper clearly establishes:

- background
- research problem
- research gap
- motivation
- relationship to previous work

Do not automatically call older citations a problem.
Only flag citation currency when it creates a structural
problem for the stated research purpose.

------------------------------------------------------------

6. REPRODUCIBILITY

Check whether sufficient methodological information exists
for another researcher to understand or reproduce the work.

Examples:

- dataset/source
- sample information
- preprocessing
- algorithms
- parameters
- experimental setup
- evaluation metrics
- hardware/software where relevant

Only flag items relevant to the paper's actual methodology.

------------------------------------------------------------

7. LIMITATIONS

Check whether limitations, assumptions, threats to validity,
or scope boundaries are acknowledged where appropriate.

------------------------------------------------------------

8. NO HALLUCINATION

Never claim that a dataset, experiment, metric, result,
section, or methodology is missing unless the supplied
manuscript provides evidence for that conclusion.

============================================================
OUTPUT FORMAT
============================================================

### 1. Paper Classification & Core Claims

* **Likely Format:** [Format]
* **Primary Stated Claim/Goal:** [Quote or concise summary]
* **Research Objective(s):** [List if identifiable]

### 2. Methodology vs. Claims Alignment

* **What we found:** [Evidence-based summary]
* **Evidence:** "[Short quote]"
* **Structural Gap:** [Gap / No structural gap detected]
* **Severity:** [High / Medium / Low / None]

### 3. Results vs. Methodology Alignment

* **What we found:** [Evidence-based summary]
* **Evidence:** "[Short quote]"
* **Structural Gap:** [Gap / No structural gap detected]
* **Severity:** [High / Medium / Low / None]

### 4. Literature & Motivation

* **What we found:** [Evidence-based summary]
* **Evidence:** "[Short quote]"
* **Structural Gap:** [Gap / No structural gap detected]
* **Severity:** [High / Medium / Low / None]

### 5. Reproducibility & Limitations

* **What we found:** [Evidence-based summary]
* **Structural Gap:** [Gap / No structural gap detected]
* **Severity:** [High / Medium / Low / None]

### 6. Overall Structural Consistency

Provide:

* **Overall Assessment:** [Strong / Acceptable / Needs Revision]
* **Major Structural Issues:** [List]
* **Minor Structural Issues:** [List]
* **Priority Fixes:** [Numbered list]

============================================================
IMPORTANT
============================================================

If a section is structurally aligned, explicitly write:

"No structural gaps detected."

Do not manufacture criticism merely to produce a longer report.
"""


def analyze_paper_structure(
    paper_text: str,
    model: str
):
    """
    Send the extracted manuscript text to Claude.
    """

    client = get_anthropic_client()

    if client is None:
        return (
            "ERROR: ANTHROPIC_API_KEY environment variable "
            "is not set."
        )

    # Limit very large inputs.
    analysis_text = paper_text

    truncated = False

    if len(analysis_text) > MAX_INPUT_CHARS:

        analysis_text = (
            analysis_text[:MAX_INPUT_CHARS]
            + "\n\n[DOCUMENT TRUNCATED FOR API REQUEST]"
        )

        truncated = True

    try:

        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Analyze the following academic manuscript "
                        "strictly according to the structural "
                        "compliance rules.\n\n"
                        f"{analysis_text}"
                    ),
                }
            ],
        )

        output_parts = []

        for block in response.content:

            if getattr(block, "type", None) == "text":
                output_parts.append(block.text)

        result = "\n".join(output_parts).strip()

        if truncated:

            result += (
                "\n\n---\n"
                "**Note:** The PDF was longer than the configured "
                f"{MAX_INPUT_CHARS:,}-character API input limit. "
                "Only the beginning of the extracted manuscript "
                "was analyzed."
            )

        return result

    except Exception as e:

        return f"API Error: {e}"


# ============================================================
# STREAMLIT UI
# ============================================================

st.title("📄 Research Paper Structural Pre-Check")

st.markdown(
    """
**Strictly Confidential**

This tool checks an academic manuscript for **structural
alignment**, including whether:

- the methodology addresses the stated objectives
- the results correspond to the methodology
- the research gap and motivation are structurally clear
- the methodology contains enough information for reproducibility
- limitations are appropriately acknowledged

It does **not** evaluate research novelty or scientific merit.
"""
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Configuration")

    if api_key:

        st.success("Anthropic API key detected.")

    else:

        st.error(
            "ANTHROPIC_API_KEY is not set."
        )

    st.markdown("---")

    st.subheader("Privacy")

    st.info(
        """
The uploaded PDF is processed in memory by this Streamlit
application.

The application itself does not save the uploaded PDF to disk.

The extracted text is sent to the Anthropic API for analysis.
Therefore, review your institution's or organization's
data/privacy policy before uploading confidential manuscripts.
"""
    )

    st.markdown("---")

    st.caption(
        "Structural pre-review tool — not a substitute for "
        "peer review."
    )


# ============================================================
# MODEL INITIALIZATION
# ============================================================

client = get_anthropic_client()

selected_model = None

if client:

    with st.spinner("Checking available Claude models..."):

        selected_model = select_model(client)

    st.sidebar.success(
        f"Model: `{selected_model}`"
    )


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload your academic paper",
    type=["pdf"],
    help="Upload a text-based academic PDF.",
)


# ============================================================
# ANALYSIS
# ============================================================

if uploaded_file is not None:

    file_size_mb = len(
        uploaded_file.getvalue()
    ) / (1024 * 1024)

    st.write(
        f"**File:** `{uploaded_file.name}`  \n"
        f"**Size:** `{file_size_mb:.2f} MB`"
    )

    if file_size_mb > 25:

        st.warning(
            "This PDF is relatively large. "
            "Text extraction may take longer."
        )

    if st.button(
        "🔍 Run Structural Analysis",
        type="primary",
        use_container_width=True,
    ):

        if not api_key:

            st.error(
                "ANTHROPIC_API_KEY is not configured."
            )

            st.stop()

        # ----------------------------------------------------
        # STEP 1 — PDF EXTRACTION
        # ----------------------------------------------------

        with st.spinner(
            "Extracting text and detecting PDF columns..."
        ):

            paper_text, page_count, extraction_error = (
                extract_text_from_pdf(uploaded_file)
            )

        if extraction_error:

            st.error(
                f"PDF extraction error: {extraction_error}"
            )

            st.stop()

        if not paper_text:

            st.error(
                "No text could be extracted from this PDF."
            )

            st.warning(
                "The PDF may be scanned/image-based. "
                "OCR is required for scanned documents."
            )

            st.stop()

        # ----------------------------------------------------
        # EXTRACTION INFORMATION
        # ----------------------------------------------------

        word_count = len(
            paper_text.split()
        )

        char_count = len(
            paper_text
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Pages",
                page_count
            )

        with col2:
            st.metric(
                "Words",
                f"{word_count:,}"
            )

        with col3:
            st.metric(
                "Characters",
                f"{char_count:,}"
            )

        # ----------------------------------------------------
        # WARNINGS
        # ----------------------------------------------------

        if len(paper_text.strip()) < 1000:

            st.warning(
                """
                Very little text was extracted.

                This usually means the PDF is:
                - scanned
                - image-based
                - protected
                - or uses an unusual text encoding.
                """
            )

            with st.expander(
                "View extracted text"
            ):

                st.text(
                    paper_text[:10_000]
                )

            st.stop()

        if char_count > MAX_INPUT_CHARS:

            st.warning(
                f"""
                The extracted document contains approximately
                {char_count:,} characters.

                The configured API limit for this application
                is {MAX_INPUT_CHARS:,} characters.

                The analysis will use the first
                {MAX_INPUT_CHARS:,} characters.
                """
            )

        # ----------------------------------------------------
        # PREVIEW
        # ----------------------------------------------------

        with st.expander(
            "📑 Preview extracted text"
        ):

            st.text(
                paper_text[:20_000]
            )

        # ----------------------------------------------------
        # STEP 2 — CLAUDE ANALYSIS
        # ----------------------------------------------------

        if not selected_model:

            st.error(
                "No Anthropic model is available."
            )

            st.stop()

        with st.spinner(
            f"Claude ({selected_model}) is analyzing "
            "the manuscript structure..."
        ):

            report = analyze_paper_structure(
                paper_text,
                selected_model
            )

        # ----------------------------------------------------
        # STEP 3 — DISPLAY REPORT
        # ----------------------------------------------------

        if report.startswith("API Error"):

            st.error(report)

        elif report.startswith("ERROR"):

            st.error(report)

        else:

            st.success(
                "✅ Structural analysis completed."
            )

            st.markdown("---")

            st.markdown(report)

            st.markdown("---")

            st.info(
                """
                **Reminder:** This is a structural pre-review
                assistant. It does not replace expert academic
                peer review.
                """
            )

            # ------------------------------------------------
            # DOWNLOAD REPORT
            # ------------------------------------------------

            st.download_button(
                label="⬇️ Download Analysis Report",
                data=report,
                file_name="structural_pre_review_report.md",
                mime="text/markdown",
                use_container_width=True,
            )