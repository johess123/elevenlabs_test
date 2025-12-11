import os
import requests
import asyncio
import json
import websockets
from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from elevenlabs.client import ElevenLabs
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI()

# API Key check
API_KEY = os.getenv("ELEVENLABS_API_KEY")
if not API_KEY:
    print("Warning: ELEVENLABS_API_KEY is not set in environment variables.")

# Initialize ElevenLabs Client
client = ElevenLabs(api_key=API_KEY)

class TTSRequest(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/api/tts")
async def text_to_speech(request: TTSRequest):
    """
    Convert text to speech using ElevenLabs Python SDK (HTTP Streaming).
    """
    if not API_KEY:
        raise HTTPException(status_code=500, detail="API Key not configured")
    
    try:
        # Default voice: "Rachel" or similar common ID if not specified.
        # Rachel Voice ID: 21m00Tcm4TlvDq8ikWAM (Common default)
        
        # Generator returning bytes
        audio_generator = client.text_to_speech.convert(
            voice_id="21m00Tcm4TlvDq8ikWAM", 
            output_format="mp3_44100_128",
            text=request.text,
            model_id="eleven_multilingual_v2"
        )
        
        return StreamingResponse(audio_generator, media_type="audio/mpeg")
        
    except Exception as e:
        print(f"TTS Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.websocket("/ws/tts")
async def websocket_tts_endpoint(websocket: WebSocket, voice_id: str = "21m00Tcm4TlvDq8ikWAM"):
    """
    WebSocket endpoint that proxies text to ElevenLabs TTS WebSocket API.
    """
    await websocket.accept()

    if not API_KEY:
        await websocket.close(code=1008, reason="API Key not configured")
        return

    # ElevenLabs TTS WebSocket Endpoint
    # Model ID: eleven_multilingual_v2
    MODEL_ID = "eleven_multilingual_v2"
    
    ELEVENLABS_WS_URL = f"wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream-input?model_id={MODEL_ID}"

    try:
        async with websockets.connect(
            ELEVENLABS_WS_URL,
            additional_headers={"xi-api-key": API_KEY}
        ) as el_ws:
            
            # Task to forward messages from ElevenLabs to Client
            async def listen_to_elevenlabs():
                try:
                    async for message in el_ws:
                        await websocket.send_text(message)
                except Exception as e:
                    print(f"Error receiving from ElevenLabs TTS: {e}")

            listener_task = asyncio.create_task(listen_to_elevenlabs())

            try:
                # Forward messages from Client to ElevenLabs
                while True:
                    data = await websocket.receive_text()
                    # Data should be JSON formatted for ElevenLabs
                    await el_ws.send(data)
            except WebSocketDisconnect:
                print("Client disconnected from TTS WS")
            except Exception as e:
                print(f"Error processing client data for TTS: {e}")
            finally:
                listener_task.cancel()
                
    except Exception as e:
        print(f"WebSocket TTS Connection Error: {e}")
        await websocket.close(code=1011, reason=str(e))


@app.websocket("/ws/stt")
async def websocket_stt_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint that proxies audio to ElevenLabs Realtime STT API.
    """
    await websocket.accept()
    
    if not API_KEY:
        await websocket.close(code=1008, reason="API Key not configured")
        return

    # ElevenLabs Realtime STT Endpoint
    # Remove model_id if not strictly required, or try 'scribe_v1_base'
    # According to some docs, for realtime it might just be 'scribe_v1' or default.
    # However, user reported 1008 policy violation, often due to model mismatch or missing params.
    # Let's try removing model_id to let it default, or keep it if we are sure.
    # But wait, the error 1008 often means invalid audio format OR invalid model for the tier/account.
    # Let's try to remove model_id parameter first to see if default works, 
    # or ensure we are using the correct one.
    
    ELEVENLABS_WS_URL = f"wss://api.elevenlabs.io/v1/speech-to-text/realtime?audio_format=pcm_16000"
    
    try:
        async with websockets.connect(
            ELEVENLABS_WS_URL, 
            additional_headers={"xi-api-key": API_KEY}
        ) as el_ws:
            
            # Start a task to listen to ElevenLabs and forward to Client
            async def listen_to_elevenlabs():
                try:
                    async for message in el_ws:
                        # Message is JSON string
                        await websocket.send_text(message)
                except Exception as e:
                    print(f"Error receiving from ElevenLabs: {e}")

            listener_task = asyncio.create_task(listen_to_elevenlabs())
            
            try:
                # Listen to Client and forward to ElevenLabs
                while True:
                    data = await websocket.receive_text()
                    await el_ws.send(data)
            except WebSocketDisconnect:
                print("Client disconnected")
            except Exception as e:
                print(f"Error processing client data: {e}")
            finally:
                listener_task.cancel()
                
    except Exception as e:
        print(f"WebSocket Error: {e}")
        await websocket.close(code=1011, reason=str(e))

@app.post("/api/stt")
async def speech_to_text(file: UploadFile = File(...)):
    """
    Convert audio file to text using ElevenLabs Scribe API (via requests).
    """
    if not API_KEY:
        raise HTTPException(status_code=500, detail="API Key not configured")

    try:
        # ElevenLabs Scribe Endpoint
        url = "https://api.elevenlabs.io/v1/speech-to-text"
        
        # Read file content
        content = await file.read()
        
        # Prepare multipart/form-data
        files = {
            'file': (file.filename, content, file.content_type),
            'model_id': (None, 'scribe_v1')
        }
        
        headers = {
            "xi-api-key": API_KEY
        }
        
        response = requests.post(url, headers=headers, files=files)
        
        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, detail=f"ElevenLabs API Error: {response.text}")
            
        data = response.json()
        
        return JSONResponse(content=data)
        
    except Exception as e:
        print(f"STT Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
