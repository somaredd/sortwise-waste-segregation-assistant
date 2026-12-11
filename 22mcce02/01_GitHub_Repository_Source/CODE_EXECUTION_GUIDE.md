# SortWise — Code Execution Guide

## Requirements
- Node.js 20 or newer.
- llama.cpp for the local chatbot (the llama executable must be on PATH).
- Internet for the first Qwen model download (about 3 GB) and initial browser model/runtime assets.
- Enough disk space and memory for the local language model.

## Start the app
1. Open a terminal in 01_GitHub_Repository_Source.
2. Copy .env.example to .env. If llama is not on PATH, edit LLAMA_BIN to the absolute path of the llama.cpp executable.
3. Run npm start.
4. Open http://127.0.0.1:8000/ in a browser.
5. The first startup downloads the Qwen3.5 4B Q4_K_M chat model and may take several minutes. Wait for the local model service to finish starting before trying chat.

The chat uses the free local llama.cpp service by default on port 9931. The web application uses port 8000. To change either port, edit PORT or LLAMA_PORT in .env before starting.

## If a port is already in use
- Open the existing SortWise page if the application is already running.
- On macOS, inspect a listener with lsof -nP -iTCP:8000 -sTCP:LISTEN or substitute 9931.
- Reuse the existing service or stop only the process you identified before starting another instance.
- Alternatively, select unused values for PORT and LLAMA_PORT in .env.

## Demonstrate the features
- Search banana peel, plastic bottle, or battery and review the category, preparation steps, and reuse advice.
- Upload one clear item photo and read the model-path label and suggested stream. Image results are suggestions; confirm the material yourself.
- Open Ask SortWise and ask about sorting, composting, reuse, batteries, or e-waste.
- Start a quiz, answer three questions, and observe feedback and the saved best score.
- Mark the daily rinse-and-reset challenge complete.
- Switch the main interface between English and Hindi.

## Stop the app
Press Ctrl+C in the terminal running npm start.

## Code and model layout
- server.mjs: local web server and local-model chat proxy.
- outputs/index.html, outputs/style.css, outputs/app.js: user interface and client logic.
- outputs/models/waste-classifier/: exported ONNX photo classifier, item catalog, and recorded metrics.
- outputs/model-training/: dataset preparation, import, training, and evaluation scripts.
- Chat language model weights are downloaded on first launch and are not bundled in this submission.

## Limits and safety
The photo model classifies broad waste streams; it cannot recognize every item or infer hidden materials. Chat responses can also be incorrect. Keep batteries, electronics, medicines, chemicals, bulbs, and sharps out of ordinary bins, and follow current municipal or authorised collection instructions. The project is an educational prototype.
