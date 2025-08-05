# 🌾 TerraAI

TerraAI is a FastAPI backend for smart agriculture, offering crop recommendations, soil and weed detection from images, and interactive access to historical data via generative AI.

---

## 🧠 Features

- **Crop Recommendation:** Suggests crops based on soil parameters (N, P, K, temperature, humidity, pH, rainfall).
- **Soil Type Detection:** Classifies soil type from uploaded images.
- **Weed Detection:** Identifies weed-infested regions in field images.
- **Historical Data Q&A:** Natural language queries on agricultural datasets.
- **Multi-Modal LLM Chat:** Chat with a language model using text and images.

---

## ⚙️ Tech Stack

- PyTorch
- FastAPI
- Langgraph
- Docker & Docker Compose
- Cloudflare Tunnel

---

## 🚀 Getting Started

### Local Development

1. Clone and enter the repo:
    
2. Create and activate a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # macOS/Linux
    ```
3. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
4. Add a `.env` file in the root directory (see example in repo).
5. Run the server:
    ```bash
    uvicorn main:app --reload
    ```

### Docker (Local)

1. Ensure Docker & Docker Compose are installed.
2. Add a `.env` file in the root directory.
3. Edit `docker-compose.yml`:
    - Uncomment the `ports` section.
    - Comment out the `networks` section.
4. Build and run:
    ```bash
    sudo docker compose build
    sudo docker compose up -d
    ```
    Access at [http://localhost:8000](http://localhost:8000).

### Docker & Cloudflare Tunnel (Production)

1. Install Docker, Docker Compose, and set up Cloudflare Tunnel.
2. Create a shared Docker network:
    ```bash
    sudo docker network create projects-net
    ```
3. Add a `.env` file.
4. Build and run:
    ```bash
    sudo docker compose build
    sudo docker compose up -d
    ```
5. Configure Cloudflare Tunnel to route traffic to your API container in `projects-net`.

---

## 📡 API Endpoints

- **POST `/predictCrop`**: Crop recommendation (soil parameters in JSON).
- **POST `/predictSoil`**: Soil type detection (image upload).
- **POST `/detect-weeds`**: Weed detection (image upload).
- **POST `/chatHistoricModel`**: Query historical data.
- **POST `/chatWithLLM`**: Multi-modal chat.

---

## 🤝 Contributing

1. Fork the repo.
2. Create a feature/bugfix branch.
3. Commit changes.
4. Submit a pull request.

## 📄