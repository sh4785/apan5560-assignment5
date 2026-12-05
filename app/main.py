"""FastAPI server for the course's generative models.

- GAN on MNIST (Assignment 3)
- Diffusion model on CIFAR-10 (Assignment 4)
- Energy-Based Model on CIFAR-10 (Assignment 4)
- Word-level GPT (Module 9 GPT Practical) and its RL post-trained version (Assignment 5)

Run locally:  uvicorn app.main:app --reload
Docs:         http://localhost:8000/docs
"""
import base64
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from helper_lib.model import Generator, EnergyModel, UNet
from helper_lib.utils import load_model
from helper_lib.generator import generate_samples, samples_to_png
from helper_lib.diffusion import Diffusion
from helper_lib.ebm import generate_ebm_samples
from helper_lib.gpt import GPT, SEQ_LEN, generate, load_vocab, tokenize
from helper_lib.rl import MAX_PROMPT_LEN, follows_format

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
GAN_PATH = MODELS_DIR / "gan_generator.pth"
DIFFUSION_PATH = MODELS_DIR / "diffusion_unet.pth"
EBM_PATH = MODELS_DIR / "ebm.pth"
GPT_BASE_PATH = MODELS_DIR / "gpt_base.pth"
GPT_RL_PATH = MODELS_DIR / "gpt_rl.pth"
GPT_VOCAB_PATH = MODELS_DIR / "gpt_vocab.json"

app = FastAPI(title="Generative AI API",
              description="MNIST GAN + CIFAR-10 diffusion and energy-based models + GPT with RL post-training")


def _load(model, path: Path):
    return load_model(model, str(path), device="cpu") if path.exists() else None


generator = _load(Generator(), GAN_PATH)
diffusion_model = _load(UNet(), DIFFUSION_PATH)
diffusion = Diffusion(T=1000)
ebm_model = _load(EnergyModel(), EBM_PATH)
gpt_vocab, gpt_inv_vocab = load_vocab(str(GPT_VOCAB_PATH)) if GPT_VOCAB_PATH.exists() else (None, None)
gpt_base = _load(GPT(), GPT_BASE_PATH)
gpt_rl = _load(GPT(), GPT_RL_PATH)


def _require(model, name: str, script: str):
    if model is None:
        raise HTTPException(status_code=503, detail=f"{name} weights not found. Run `python {script}` first.")
    return model


def _b64_response(imgs, upscale: int, **meta):
    png = samples_to_png(imgs, upscale=upscale)
    return {**meta, "image_format": "png", "image_base64": base64.b64encode(png).decode("utf-8")}


@app.get("/")
def root():
    return {
        "message": "API is running. Visit /docs to try the endpoints.",
        "gan_model_loaded": generator is not None,
        "diffusion_model_loaded": diffusion_model is not None,
        "ebm_model_loaded": ebm_model is not None,
        "gpt_base_loaded": gpt_base is not None,
        "gpt_rl_loaded": gpt_rl is not None,
    }


# ---------------------------------------------------------------------------
# GAN (MNIST digits) - Assignment 3
# ---------------------------------------------------------------------------
class GanRequest(BaseModel):
    num_samples: int = Field(16, ge=1, le=64, description="How many digits to generate")
    seed: Optional[int] = Field(None, description="Optional random seed for reproducible output")


@app.post("/gan/generate")
def gan_generate(req: GanRequest):
    """Generate MNIST digits; returns the grid as a base64-encoded PNG."""
    imgs = generate_samples(_require(generator, "GAN", "train_gan.py"), num_samples=req.num_samples, seed=req.seed)
    return _b64_response(imgs, upscale=1, num_samples=req.num_samples, seed=req.seed)


@app.get("/gan/generate_image", responses={200: {"content": {"image/png": {}}}})
def gan_generate_image(num_samples: int = Query(16, ge=1, le=64), seed: Optional[int] = None):
    """Generate MNIST digits and return the PNG directly (open in a browser)."""
    imgs = generate_samples(_require(generator, "GAN", "train_gan.py"), num_samples=num_samples, seed=seed)
    return Response(content=samples_to_png(imgs), media_type="image/png")


# ---------------------------------------------------------------------------
# Diffusion model (CIFAR-10) - Assignment 4
# ---------------------------------------------------------------------------
class DiffusionRequest(BaseModel):
    num_samples: int = Field(16, ge=1, le=64, description="How many images to generate")
    steps: int = Field(100, ge=1, le=1000, description="Denoising steps (1000 = full DDPM). More = slower")
    seed: Optional[int] = Field(None, description="Optional random seed")


@app.post("/diffusion/generate")
def diffusion_generate(req: DiffusionRequest):
    """Start from pure Gaussian noise and denoise step by step with the UNet; returns base64 PNG grid."""
    model = _require(diffusion_model, "Diffusion", "train_diffusion.py")
    imgs = diffusion.sample(model, num_samples=req.num_samples, steps=req.steps, seed=req.seed)
    return _b64_response(imgs, upscale=4, num_samples=req.num_samples, steps=req.steps, seed=req.seed)


@app.get("/diffusion/generate_image", responses={200: {"content": {"image/png": {}}}})
def diffusion_generate_image(num_samples: int = Query(16, ge=1, le=64), steps: int = Query(100, ge=1, le=1000),
                             seed: Optional[int] = None):
    """Same as POST /diffusion/generate but returns the PNG directly (open in a browser)."""
    model = _require(diffusion_model, "Diffusion", "train_diffusion.py")
    imgs = diffusion.sample(model, num_samples=num_samples, steps=steps, seed=seed)
    return Response(content=samples_to_png(imgs, upscale=4), media_type="image/png")


# ---------------------------------------------------------------------------
# Energy-Based Model (CIFAR-10) - Assignment 4
# ---------------------------------------------------------------------------
class EbmRequest(BaseModel):
    num_samples: int = Field(16, ge=1, le=64, description="How many images to generate")
    steps: int = Field(200, ge=1, le=1000, description="Langevin dynamics steps")
    step_size: float = Field(10.0, gt=0, le=100, description="Langevin step size")
    seed: Optional[int] = Field(None, description="Optional random seed")


@app.post("/ebm/generate")
def ebm_generate(req: EbmRequest):
    """Start from uniform noise and run Langevin dynamics (gradient descent on the IMAGE) to reach low energy."""
    model = _require(ebm_model, "EBM", "train_ebm.py")
    imgs = generate_ebm_samples(model, num_samples=req.num_samples, steps=req.steps,
                                step_size=req.step_size, seed=req.seed)
    return _b64_response(imgs, upscale=4, num_samples=req.num_samples, steps=req.steps, seed=req.seed)


@app.get("/ebm/generate_image", responses={200: {"content": {"image/png": {}}}})
def ebm_generate_image(num_samples: int = Query(16, ge=1, le=64), steps: int = Query(200, ge=1, le=1000),
                       seed: Optional[int] = None):
    """Same as POST /ebm/generate but returns the PNG directly (open in a browser)."""
    model = _require(ebm_model, "EBM", "train_ebm.py")
    imgs = generate_ebm_samples(model, num_samples=num_samples, steps=steps, seed=seed)
    return Response(content=samples_to_png(imgs, upscale=4), media_type="image/png")


# ---------------------------------------------------------------------------
# GPT text generation: base model vs RL post-trained model - Assignment 5
# ---------------------------------------------------------------------------
class TextRequest(BaseModel):
    prompt: str = Field("what do you think of the count", description="1-8 words; longer prompts keep the last 8")
    temperature: float = Field(1.0, gt=0, le=2.0, description="Sampling temperature")
    seed: Optional[int] = Field(None, description="Optional random seed")


def _gpt_answer(model, name, req: TextRequest):
    model = _require(model, name, "train_gpt.py" if name == "GPT" else "train_rl.py")
    if gpt_vocab is None:
        raise HTTPException(status_code=503, detail="models/gpt_vocab.json not found. Run `python train_gpt.py` first.")
    words = tokenize(req.prompt)[-MAX_PROMPT_LEN:]
    if not words:
        raise HTTPException(status_code=422, detail="Prompt has no words.")
    prompt = " ".join(words)
    _, response = generate(model, gpt_vocab, gpt_inv_vocab, prompt, max_new_tokens=SEQ_LEN - len(words),
                           temperature=req.temperature, seed=req.seed)
    return {"prompt": prompt, "response": response, "follows_format": follows_format(response.split())}


@app.post("/gpt/generate")
def gpt_generate(req: TextRequest):
    """Base GPT from the Module 9 practical (before RL): continues the prompt in the style of the novel."""
    return _gpt_answer(gpt_base, "GPT", req)


@app.post("/gpt/generate_rl")
def gpt_generate_rl(req: TextRequest):
    """RL post-trained GPT: answers in the format 'that is a great question ... let me know if you have any
    other questions'."""
    return _gpt_answer(gpt_rl, "RL GPT", req)


@app.post("/gpt/compare")
def gpt_compare(req: TextRequest):
    """Same prompt and seed through both models, side by side."""
    return {"base_model": _gpt_answer(gpt_base, "GPT", req), "rl_model": _gpt_answer(gpt_rl, "RL GPT", req)}
