import os
import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
import numpy as np

from asr_service import NemoStreamingASRService, ASRResult

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Load configurations from environment variables
MODEL_NAME = os.getenv("ASR_MODEL", "nvidia/parakeet_realtime_eou_120m-v1")
DEVICE = os.getenv("ASR_DEVICE", "cuda")
SAMPLE_RATE = int(os.getenv("ASR_SAMPLE_RATE", "16000"))
CHUNK_SIZE_IN_SECS = float(os.getenv("ASR_CHUNK_SIZE_IN_SECS", "0.08"))

# Compute how many bytes represent a single chunk of audio
# 16000 samples/sec * 0.08 secs * 2 bytes/sample (16-bit PCM) = 2560 bytes
BYTES_PER_SAMPLE = 2
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_SIZE_IN_SECS)
CHUNK_BYTES = CHUNK_SAMPLES * BYTES_PER_SAMPLE

asr_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global asr_service
    logger.info(f"Initializing NemoStreamingASRService on device '{DEVICE}'...")
    try:
        asr_service = NemoStreamingASRService(
            model=MODEL_NAME,
            device=DEVICE,
            sample_rate=SAMPLE_RATE,
            chunk_size_in_secs=CHUNK_SIZE_IN_SECS
        )
        logger.info("NemoStreamingASRService loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load NemoStreamingASRService: {e}", exc_info=True)
        raise e
    yield
    logger.info("Shutting down...")

app = FastAPI(lifespan=lifespan)

# Endpoint to serve the front-end client
@app.get("/")
async def get_index():
    client_dir = os.path.join(os.path.dirname(__file__), "client")
    index_path = os.path.join(client_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse("<h3>Client index.html not found! Ensure the 'client' directory exists.</h3>", status_code=404)

# WebSocket streaming ASR endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("Client connected to ASR WebSocket.")
    
    if asr_service is None:
        logger.error("ASR service is not initialized.")
        await websocket.send_json({"error": "ASR service is not initialized on the server."})
        await websocket.close()
        return

    # Reset ASR state for a new stream session
    asr_service.reset_state()
    
    # Internal buffer to gather raw bytes until we have a complete chunk of CHUNK_BYTES
    audio_accumulator = bytearray()
    
    try:
        while True:
            # Receive message from WebSocket
            message = await websocket.receive()
            
            # Check for client disconnect
            if message.get("type") == "websocket.disconnect":
                logger.info("Client disconnected from ASR WebSocket (received disconnect message).")
                break
            
            if "bytes" in message:
                data = message["bytes"]
                audio_accumulator.extend(data)
                
                # Sift through accumulator and process chunks of exactly CHUNK_BYTES
                while len(audio_accumulator) >= CHUNK_BYTES:
                    chunk = bytes(audio_accumulator[:CHUNK_BYTES])
                    # Remove processed bytes from accumulator
                    del audio_accumulator[:CHUNK_BYTES]
                    
                    # Run ASR transcription in a separate thread to avoid blocking the asyncio event loop
                    result: ASRResult = await asyncio.to_thread(asr_service.transcribe, chunk)
                    
                    # Only send updates if text is transcribed or is_final is True
                    if result.text.strip() or result.is_final:
                        response_data = {
                            "text": result.text,
                            "is_final": result.is_final,
                            "eou_prob": result.eou_prob,
                            "eob_prob": result.eob_prob,
                            "eou_latency": result.eou_latency,
                            "eob_latency": result.eob_latency,
                            "processing_time": result.processing_time
                        }
                        await websocket.send_json(response_data)
                        
            elif "text" in message:
                text_data = message["text"]
                logger.info(f"Received text message from client: {text_data}")
                if text_data == "reset":
                    logger.info("Resetting ASR service state as requested by client.")
                    asr_service.reset_state()
                    audio_accumulator.clear()
                    await websocket.send_json({"status": "reset_completed"})
                    
    except WebSocketDisconnect:
        logger.info("Client disconnected from ASR WebSocket.")
    except Exception as e:
        logger.error(f"Error during ASR WebSocket stream: {e}", exc_info=True)
    finally:
        # Guarantee cleanup on disconnect or failure
        asr_service.reset_state()
        logger.info("ASR session cleaned up.")

# Mount the static directory to serve client assets (e.g. app.js)
app.mount("/client", StaticFiles(directory="client"), name="client")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, log_level="info")
