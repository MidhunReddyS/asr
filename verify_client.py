import asyncio
import websockets
import json
import numpy as np

async def test_client():
    uri = "ws://localhost:8000/ws"
    print(f"Connecting to ASR WebSocket server at {uri}...")
    
    try:
        async with websockets.connect(uri) as websocket:
            print("Connected successfully!")
            
            # Send a reset signal to initialize/clear state
            print("Sending reset...")
            await websocket.send("reset")
            resp = await websocket.recv()
            print(f"Server response to reset: {resp}")
            
            # Generate 2 seconds of 16kHz mono audio (440Hz sine wave)
            # 16000 samples/sec * 2 secs = 32000 samples
            # Each sample is a 16-bit PCM integer
            sample_rate = 16000
            duration = 2.0
            t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
            audio = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
            audio_bytes = audio.tobytes()
            
            # Send audio in 0.08s chunks
            # 16000 * 0.08 * 2 = 2560 bytes
            chunk_size = 2560
            print(f"Streaming {len(audio_bytes)} bytes of simulated audio in chunks of {chunk_size} bytes...")
            
            for i in range(0, len(audio_bytes), chunk_size):
                chunk = audio_bytes[i:i+chunk_size]
                if len(chunk) < chunk_size:
                    break
                await websocket.send(chunk)
                await asyncio.sleep(0.08)  # simulate real-time delay
                
                # Check for any immediate incoming messages from the server
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=0.01)
                    data = json.loads(response)
                    print(f"Received from server: {data}")
                except asyncio.TimeoutError:
                    pass
            
            # Wait a moment for any final trailing transcripts
            print("Waiting for any trailing responses...")
            try:
                while True:
                    response = await asyncio.wait_for(websocket.recv(), timeout=1.0)
                    data = json.loads(response)
                    print(f"Trailing response: {data}")
            except asyncio.TimeoutError:
                print("No more responses.")
                
            print("Verification test completed successfully.")
            
    except Exception as e:
        print(f"\nError during verification test: {e}")
        print("Ensure the Docker container is running and healthy at port 8000.")

if __name__ == "__main__":
    asyncio.run(test_client())
