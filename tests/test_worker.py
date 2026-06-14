"""Tests for Celery worker helpers."""


def test_build_display_name_uses_year_venue_and_title_before_colon():
    from backend.worker import _build_display_name

    name = _build_display_name(
        "2026",
        "ICLR",
        "FlowCast: Advancing Precipitation Nowcasting with Conditional Flow Matching",
    )

    assert name == "2026_ICLR_FlowCast.pdf"


def test_build_display_name_uses_arxiv_as_venue():
    from backend.worker import _build_display_name

    name = _build_display_name(
        "2022",
        "arXiv",
        "High-Resolution Image Synthesis with Latent Diffusion Models",
    )

    assert name == "2022_arXiv_High-Resolution_Image_Synthesis_with_Latent_Diffusion_Models.pdf"


def test_unique_file_path_adds_suffix_without_overwriting(tmp_path):
    from backend.worker import _unique_file_path

    existing = tmp_path / "2026_ICLR_FlowCast.pdf"
    existing.write_bytes(b"old pdf")

    path = _unique_file_path(str(tmp_path), existing.name)

    assert path.endswith("2026_ICLR_FlowCast_2.pdf")
