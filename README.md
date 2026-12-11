# SortWise

**Interactive Waste Segregation and Recycling Assistant**

SortWise is a browser-based student project for the theme **Swachh & Sustainable Bharat**. It provides household waste sorting guidance, image suggestions, reuse ideas, a quiz, progress tracking, multilingual labels, and a locally hosted chat assistant.

## Run the application

Requirements: Node.js 20 or newer. From this folder:

```sh
npm start
```

Open `http://127.0.0.1:8000/`.

The chat uses llama.cpp and a local Qwen3.5 4B GGUF model. See [CODE_EXECUTION_GUIDE.md](22mcce02/01_GitHub_Repository_Source/CODE_EXECUTION_GUIDE.md) for first-run setup, including the model download. The photo classifier runs in the browser; its first use downloads model assets. See [the training guide](outputs/model-training/README.md) for the image-classifier workflow.

## Contents

- `server.mjs`, `outputs/`: app server and browser interface
- `outputs/model-training/`: dataset preparation and training workflow
- `outputs/models/`: exported waste classifier and item catalog
- `outputs/`: final report, term paper, presentation, and execution walkthrough
- `22mcce02/`: organized submission package and detailed execution documentation

## Project information

- Student: Kuncham Venkata Soma Sekhar Reddy
- Roll number: 22MCCe02
- Theme: Swachh & Sustainable Bharat

Waste guidance is educational. Local municipal collection rules differ, especially for hazardous waste. Confirm disposal requirements with the local authority.
