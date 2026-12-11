# SortWise

**Interactive Waste Segregation and Recycling Assistant**

A responsive, browser-based student project for the theme **Swachh & Sustainable Bharat**. It helps people find everyday waste sorting guidance, learn reuse ideas, take a short quiz, and track a daily eco challenge.

## Run it

Run the app from the project root with Node.js 20 or newer. SortWise chat uses a free local language model through llama.cpp; no API key or paid API calls are used. Internet access is needed once to download the model weights, and for the web fonts and first-time photo-model download. The trained waste-photo classifier also runs locally in the browser; see [model-training/README.md](model-training/README.md).

### Local AI chat setup

1. Install llama.cpp if it is not already available (`brew install llama.cpp` on macOS, `winget install llama.cpp` on Windows).
2. From the project root, copy `.env.example` to `.env`. If `llama` is on your PATH, set `LLAMA_BIN=llama`; otherwise set it to the local llama executable path.
3. Run `npm start`, then open `http://127.0.0.1:8000/`. On first launch, llama.cpp downloads the Qwen3.5 4B Q4_K_M model (about 3 GB) to `work/hf-cache` and starts it locally.

The model is Apache-2.0 licensed. Chat text stays on this computer and is sent only to the local model process. The model download is the only chat setup that needs internet; model responses do not call a paid service. The model can still make mistakes, so confirm hazardous items and local collection rules.

## Features

- Search a starter guide for common household items, with category, disposal steps, and reuse suggestions. Unknown searches ask you to choose the material stream instead of silently guessing mixed waste.
- Browse a photo from the device for zero-shot matching against common waste-item descriptions. The app runs a CLIP model in the browser; its library and model weights load from public CDNs/Hugging Face on first use, then the selected photo is analyzed locally and is not uploaded. A photo match is a suggestion, not a guarantee, and the model cannot identify every item or reliably infer hidden material composition.
- Fine-tune a lightweight four-stream image classifier from your labeled photos using the included [training workflow](model-training/README.md). After exporting the model, SortWise prefers it for image classification and loads the names/materials catalog created from your labels for text search. Until then, the CLIP zero-shot fallback remains available.
- Switch the main interface labels between English and Hindi.
- Ask the local AI-powered SortWise chat about household waste, recycling, composting, reuse, safe disposal, and follow-up questions. The Qwen3.5 chat model and the waste photo classifier are separate local models.
- Play a three-question waste sorting quiz drawn at random from a larger question bank, so items do not repeat within a round.
- Mark the daily rinse-and-reset challenge complete.
- Save item guides, quiz best score, and challenge progress in browser local storage.
- Responsive desktop and mobile layout with accessible labels and feedback announcements.

## Project details

- **Student:** Kuncham Venkata Soma Sekhar Reddy
- **Roll number:** 22MCCe02
- **Theme:** Swachh & Sustainable Bharat

Sorting rules can differ by city and waste collection provider. The guidance is educational; users should follow their local municipal instructions, especially for hazardous waste.
