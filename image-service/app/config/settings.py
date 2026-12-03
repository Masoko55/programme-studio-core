from pathlib import Path

from pydantic import Field
from pydantic import model_validator
from pydantic_settings import BaseSettings
from pydantic_settings import SettingsConfigDict


SERVICE_ROOT = Path(
    __file__
).resolve().parents[2]


class Settings(
    BaseSettings
):
    programme_data_path: Path = Path(
        "/data/programmes"
    )

    image_service_port: int = 8002

    engine_1_id: str = "flux-2"
    engine_1_label: str = "FLUX.2"

    engine_2_id: str = "sdxl-1-0"
    engine_2_label: str = "SDXL 1.0"

    engine_3_id: str = "sd-3-5-medium"
    engine_3_label: str = (
        "Stable Diffusion 3.5 Medium"
    )

    comfyui_base_url: str = (
        "http://192.168.68.115:8188"
    )

    # Retained for compatibility with old configuration; production always uses
    # native text-to-image generation.
    template_conditioning_enabled: bool = False

    comfyui_connect_timeout_seconds: float = Field(
        default=10,
        gt=0,
    )

    comfyui_generation_timeout_seconds: float = Field(
        default=1800,
        gt=0,
    )

    comfyui_poll_interval_seconds: float = Field(
        default=2,
        gt=0,
    )

    # Initial generation + 8 retries = 9 attempts.
    max_candidate_retries: int = Field(
        default=8,
        ge=0,
        le=8,
    )

    layer_2_denoise: float = Field(default=0.55, gt=0, lt=1)
    layer_3_denoise: float = Field(default=0.40, gt=0, lt=1)
    layer_4_denoise: float = Field(default=0.25, gt=0, lt=1)

    max_candidate_retry_delay_seconds: int = Field(
        default=8,
        ge=1,
        le=30,
    )

    # -----------------------------
    # Deterministic visual QA
    # -----------------------------

    quality_sample_width: int = Field(
        default=256,
        ge=64,
        le=1024,
    )

    quality_sample_height: int = Field(
        default=352,
        ge=64,
        le=1408,
    )

    # Sobel edge threshold.
    quality_edge_threshold: float = Field(
        default=35.0,
        gt=0,
    )

    # Scanline detection.
    quality_scanline_delta_threshold: float = Field(
        default=5.0,
        gt=0,
    )

    quality_scanline_active_ratio: float = Field(
        default=0.78,
        gt=0,
        le=1,
    )

    quality_scanline_direction_ratio: float = Field(
        default=2.6,
        gt=1,
    )

    quality_scanline_min_mean_delta: float = Field(
        default=7.5,
        gt=0,
    )

    # Flat / degenerate output detection.
    quality_flat_max_std: float = Field(
        default=7.0,
        gt=0,
    )

    quality_flat_max_entropy: float = Field(
        default=2.4,
        gt=0,
    )

    quality_flat_max_edge_density: float = Field(
        default=0.015,
        ge=0,
        le=1,
    )

    # Reject a candidate if one quantised colour fills almost
    # the whole page and the image contains little structure.
    quality_max_single_colour_ratio: float = Field(
        default=0.97,
        ge=0,
        le=1,
    )

    # Central programme/title safe-region validation.
    #
    # This does not require a blank centre. It only rejects
    # a centre that is too visually dense to overlay text.
    quality_center_x_start: float = Field(
        default=0.18,
        ge=0,
        le=1,
    )

    quality_center_x_end: float = Field(
        default=0.82,
        ge=0,
        le=1,
    )

    quality_center_y_start: float = Field(
        default=0.12,
        ge=0,
        le=1,
    )

    quality_center_y_end: float = Field(
        default=0.82,
        ge=0,
        le=1,
    )

    quality_center_max_edge_density: float = Field(
        # The compositor places opaque information panels in this region.
        # Accept coherent illustration behind those panels while still
        # rejecting highly repetitive/raster output through the other visual
        # quality checks.
        default=0.60,
        ge=0,
        le=1,
    )

    quality_center_max_local_contrast: float = Field(
        default=62.0,
        gt=0,
    )

    comfyui_workflow_path: Path = (
        SERVICE_ROOT
        / "workflows"
    )

    flux2_model: str = (
        "flux-2-klein-4b.safetensors"
    )

    flux2_clip: str = (
        "qwen_3_4b.safetensors"
    )

    flux2_vae: str = (
        "flux2-vae.safetensors"
    )

    sdxl_checkpoint: str = (
        "sd_xl_base_1.0.safetensors"
    )

    sd35_checkpoint: str = (
        "sd3.5_medium.safetensors"
    )

    sd35_clip_l: str = (
        "clip_l.safetensors"
    )

    sd35_clip_g: str = (
        "clip_g.safetensors"
    )

    sd35_t5: str = (
        "t5xxl_fp8_e4m3fn.safetensors"
    )

    ollama_base_url: str = (
        "http://192.168.68.115:11434"
    )
    subject_vision_model: str = "minicpm-v4.5:latest"
    subject_adherence_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    brief_fidelity_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    # Neutral soft-ranking weights; override via QUALITY_WEIGHTS JSON after
    # collecting human calibration data. Hard gates are never weighted.
    quality_weights: dict[str, float] = Field(default_factory=lambda: {
        "subject_fidelity": 1.0, "atmosphere_fidelity": 1.0,
        "motif_fidelity": 1.0, "audience_fit": 1.0,
        "composition_quality": 1.0, "visual_structure_quality": 1.0,
        "direction_distinctiveness": 1.0, "quiet_region_usability": 1.0,
        "palette_quality": 1.0,
    })
    ocr_timeout_seconds: float = Field(default=7.0, gt=0, le=60)

    gpu_lease_timeout_seconds: float = 1800

    repository_service_base_url: str = (
        "http://localhost:8003"
    )

    repository_connect_timeout_seconds: float = 10

    repository_read_timeout_seconds: float = 300

    generation_width: int = Field(
        default=1024,
        ge=256,
        le=2048,
        multiple_of=16,
    )

    generation_height: int = Field(
        default=1408,
        ge=256,
        le=2048,
        multiple_of=16,
    )

    # Native portrait buckets for the two diffusion models.  FLUX retains
    # the general generation dimensions above.
    sdxl_generation_width: int = Field(
        default=832,
        ge=256,
        le=2048,
        multiple_of=64,
    )

    sdxl_generation_height: int = Field(
        default=1216,
        ge=256,
        le=2048,
        multiple_of=64,
    )

    sd35_generation_width: int = Field(
        default=896,
        ge=256,
        le=2048,
        multiple_of=64,
    )

    sd35_generation_height: int = Field(
        default=1280,
        ge=256,
        le=2048,
        multiple_of=64,
    )

    final_image_width: int = 2480
    final_image_height: int = 3508
    final_image_dpi: int = 300

    composer_margin_x: int = 119
    composer_margin_y: int = 119

    @property
    def gpu_lease_path(
        self,
    ) -> Path:
        return (
            self.programme_data_path
            / ".gpu.lock"
        )

    @model_validator(
        mode="after"
    )
    def validate_configuration(
        self,
    ):
        if not self.programme_data_path.is_absolute():
            raise ValueError(
                "PROGRAMME_DATA_PATH must be absolute"
            )

        ids = [
            self.engine_1_id,
            self.engine_2_id,
            self.engine_3_id,
        ]

        import re

        if (
            len(set(ids)) != 3
            or not all(
                re.fullmatch(
                    r"[a-z0-9][a-z0-9-]*",
                    item,
                )
                for item in ids
            )
        ):
            raise ValueError(
                "Engine IDs must be three distinct safe slugs"
            )

        if (
            self.final_image_width,
            self.final_image_height,
            self.final_image_dpi,
        ) != (
            2480,
            3508,
            300,
        ):
            raise ValueError(
                "Final output must be 2480x3508 at 300 DPI"
            )

        if (
            self.quality_center_x_start
            >= self.quality_center_x_end
        ):
            raise ValueError(
                "QUALITY_CENTER_X_START must be less than "
                "QUALITY_CENTER_X_END"
            )

        if (
            self.quality_center_y_start
            >= self.quality_center_y_end
        ):
            raise ValueError(
                "QUALITY_CENTER_Y_START must be less than "
                "QUALITY_CENTER_Y_END"
            )

        return self

    model_config = SettingsConfigDict(
        env_file=(
            SERVICE_ROOT
            / ".env"
        ),
        env_file_encoding="utf-8",
    )


settings = Settings()
