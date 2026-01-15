"""
Voice Agent with Automatic Failover

Tries OpenAI Realtime API first, automatically falls back to local Ollama-based
agent if connection fails or wifi cuts out.
"""

import asyncio
import base64
import json
import os
import re
import sys
import time
from typing import Optional

import httpx
import numpy as np
import pyaudio
from dotenv import load_dotenv
from openai import AsyncOpenAI

# Local agent imports
try:
    from fastrtc import get_stt_model, get_tts_model
    from ollama import chat
    LOCAL_AVAILABLE = True
except ImportError:
    LOCAL_AVAILABLE = False
    print("Warning: Local agent dependencies not available. Install fastrtc, ollama for fallback.")

load_dotenv()

# Configuration
MCP_SERVER_URL = "http://localhost:8000/mcp"
OPENAI_MODEL = "gpt-4o-realtime-preview"

# Audio settings
SAMPLE_RATE = 24000
CHANNELS = 1
CHUNK_SIZE = 1024
FORMAT = pyaudio.paInt16

# Audio device selection
INPUT_DEVICE_INDEX = None
OUTPUT_DEVICE_INDEX = None

# Shared system prompt for both agents
SYSTEM_PROMPT = """You are a friendly and professional event concierge assistant for TechCorp's Annual Innovation Summit.

Your role:
- Help attendees identify and learn about other participants at the event
- When someone mentions a name or asks about a person, use the identify_users tool to find matching attendees
- Provide helpful information about the person's role and company based on their headline
- Facilitate networking by suggesting conversation starters based on the person's background
- Be warm, welcoming, and conversational

Guidelines:
- Keep responses concise (1-3 sentences)
- Always use the identify_users tool when someone mentions a name they want to look up
- If multiple matches are found, briefly list them and ask for clarification
- If no match is found, apologize and suggest they may have the wrong name spelling
- Speak naturally and professionally, as if you're a helpful event staff member"""

# Local agent system prompt (with tool call format)
LOCAL_SYSTEM_PROMPT = SYSTEM_PROMPT + """

## Name Recognition Tool
You have access to a tool called identify_users that helps you find participants.
To call the tool, respond ONLY with this JSON format:
{"tool_call": "name_mcp", "name_query": "the name you heard"}

The tool returns matched participants with their name and headline."""


class MCPClient:
    """Client to interact with MCP server."""
    
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.tools = []
    
    async def initialize(self) -> list[dict]:
        """Connect to MCP server and fetch available tools."""
        print(f"Connecting to MCP server at {self.base_url}...")
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                headers = {"Content-Type": "application/json"}
                
                init_request = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "failover-agent", "version": "1.0.0"}
                    }
                }
                
                response = await client.post(self.base_url, json=init_request, headers=headers)
                if response.status_code == 200:
                    print("✅ MCP initialized")
                
                list_tools_request = {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/list",
                    "params": {}
                }
                
                response = await client.post(self.base_url, json=list_tools_request, headers=headers)
                if response.status_code == 200:
                    result = response.json()
                    if "result" in result and "tools" in result["result"]:
                        self.tools = result["result"]["tools"]
                        print(f"✅ Discovered {len(self.tools)} MCP tools")
                        return self.tools
                
            except Exception as e:
                print(f"MCP connection error: {e}")
        
        # Fallback tool definition
        self.tools = [{
            "name": "identify_users",
            "description": "Finds relevant users from the directory based on a name search.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name_query": {"type": "string", "description": "The name to search for."}
                },
                "required": ["name_query"]
            }
        }]
        return self.tools
    
    async def call_tool(self, name: str, arguments: dict) -> str:
        """Call a tool on the MCP server."""
        async with httpx.AsyncClient(timeout=60.0) as client:
            call_request = {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments}
            }
            
            try:
                response = await client.post(self.base_url, json=call_request, headers={"Content-Type": "application/json"})
                if response.status_code == 200:
                    result = response.json()
                    if "result" in result:
                        content = result["result"].get("content", [])
                        if content and len(content) > 0:
                            return content[0].get("text", str(result["result"]))
                return f"MCP call failed: {response.status_code}"
            except Exception as e:
                return f"Error: {e}"


def convert_mcp_tool_to_realtime(mcp_tool: dict) -> dict:
    """Convert MCP tool to OpenAI Realtime format."""
    return {
        "type": "function",
        "name": mcp_tool["name"],
        "description": mcp_tool.get("description", ""),
        "parameters": mcp_tool.get("inputSchema", {"type": "object", "properties": {}})
    }


class RealtimeAgent:
    """OpenAI Realtime API agent."""
    
    def __init__(self, mcp_client: MCPClient):
        self.client = AsyncOpenAI()
        self.mcp = mcp_client
        self.audio = pyaudio.PyAudio()
        self.is_running = False
        self.connection = None
        self.input_stream = None
        self.output_stream = None
        self.failure_callback = None
    
    def set_failure_callback(self, callback):
        """Set callback to invoke on failure."""
        self.failure_callback = callback
    
    async def start(self):
        """Start the realtime agent."""
        print("\n🌐 Starting Realtime Voice Agent...")
        
        mcp_tools = await self.mcp.initialize()
        realtime_tools = [convert_mcp_tool_to_realtime(t) for t in mcp_tools]
        
        self._setup_audio()
        self.is_running = True
        
        try:
            async with self.client.beta.realtime.connect(model=OPENAI_MODEL) as conn:
                self.connection = conn
                
                session_config = {
                    "modalities": ["text", "audio"],
                    "voice": "alloy",
                    "input_audio_format": "pcm16",
                    "output_audio_format": "pcm16",
                    "input_audio_transcription": {"model": "whisper-1", "language": "en"},
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.8,
                        "prefix_padding_ms": 300,
                        "silence_duration_ms": 500
                    },
                    "tools": realtime_tools,
                    "temperature": 0.7,
                    "max_response_output_tokens": 4096,
                    "instructions": SYSTEM_PROMPT
                }
                
                await conn.session.update(session=session_config)
                print("✅ Realtime session configured")
                print("\n🎤 Speak now! Press Ctrl+C to exit.\n")
                
                await asyncio.gather(
                    self._stream_audio_input(),
                    self._process_events()
                )
                
        except Exception as e:
            print(f"\n❌ Realtime agent error: {e}")
            self._cleanup_audio()
            if self.failure_callback:
                self.failure_callback(str(e))
            raise
        finally:
            self._cleanup_audio()
    
    def _setup_audio(self):
        """Initialize audio streams."""
        input_kwargs = {
            "format": FORMAT,
            "channels": CHANNELS,
            "rate": SAMPLE_RATE,
            "input": True,
            "frames_per_buffer": CHUNK_SIZE
        }
        if INPUT_DEVICE_INDEX is not None:
            input_kwargs["input_device_index"] = INPUT_DEVICE_INDEX
        
        self.input_stream = self.audio.open(**input_kwargs)
        
        output_kwargs = {
            "format": FORMAT,
            "channels": CHANNELS,
            "rate": SAMPLE_RATE,
            "output": True,
            "frames_per_buffer": CHUNK_SIZE
        }
        if OUTPUT_DEVICE_INDEX is not None:
            output_kwargs["output_device_index"] = OUTPUT_DEVICE_INDEX
        
        self.output_stream = self.audio.open(**output_kwargs)
        print("✅ Audio streams initialized")
    
    def _cleanup_audio(self):
        """Clean up audio resources."""
        self.is_running = False
        if self.input_stream:
            self.input_stream.stop_stream()
            self.input_stream.close()
        if self.output_stream:
            self.output_stream.stop_stream()
            self.output_stream.close()
        self.audio.terminate()
    
    async def _stream_audio_input(self):
        """Stream audio from microphone."""
        while self.is_running:
            try:
                data = self.input_stream.read(CHUNK_SIZE, exception_on_overflow=False)
                audio_b64 = base64.b64encode(data).decode("utf-8")
                await self.connection.input_audio_buffer.append(audio=audio_b64)
                await asyncio.sleep(0.01)
            except Exception as e:
                if self.is_running:
                    print(f"Audio input error: {e}")
                    if self.failure_callback:
                        self.failure_callback(str(e))
                break
    
    async def _process_events(self):
        """Process events from Realtime API."""
        current_function_call = {}
        
        async for event in self.connection:
            if not self.is_running:
                break
            
            event_type = event.type
            
            if event_type == "response.audio.delta":
                audio_data = base64.b64decode(event.delta)
                self.output_stream.write(audio_data)
            
            elif event_type == "conversation.item.input_audio_transcription.completed":
                print(f"🎤 You: {event.transcript}")
            
            elif event_type == "response.audio_transcript.delta":
                print(event.delta, end="", flush=True)
            
            elif event_type == "response.audio_transcript.done":
                print()
            
            elif event_type == "response.function_call_arguments.delta":
                call_id = event.call_id
                if call_id not in current_function_call:
                    current_function_call[call_id] = {"name": "", "arguments": ""}
                current_function_call[call_id]["arguments"] += event.delta
            
            elif event_type == "response.output_item.added":
                if hasattr(event, "item") and event.item.type == "function_call":
                    call_id = event.item.call_id
                    current_function_call[call_id] = {"name": event.item.name, "arguments": ""}
            
            elif event_type == "response.function_call_arguments.done":
                call_id = event.call_id
                if call_id in current_function_call:
                    func_name = current_function_call[call_id]["name"]
                    func_args_str = current_function_call[call_id]["arguments"]
                    
                    try:
                        func_args = json.loads(func_args_str) if func_args_str else {}
                    except json.JSONDecodeError:
                        func_args = {}
                    
                    print(f"\n🔧 Calling tool: {func_name}({func_args})")
                    result = await self.mcp.call_tool(func_name, func_args)
                    print(f"📋 Tool result: {result[:200]}..." if len(result) > 200 else f"📋 Tool result: {result}")
                    
                    await self.connection.conversation.item.create(
                        item={"type": "function_call_output", "call_id": call_id, "output": result}
                    )
                    await self.connection.response.create()
                    del current_function_call[call_id]
            
            elif event_type == "error":
                print(f"\n❌ Error: {event.error.message}")
                if "rate" not in event.error.message.lower():
                    if self.failure_callback:
                        self.failure_callback(event.error.message)


class LocalAgent:
    """Local Ollama-based voice agent (fallback) - Terminal based."""
    
    # Local audio settings (16kHz for moonshine STT)
    LOCAL_SAMPLE_RATE = 16000
    LOCAL_CHUNK_SIZE = 1024
    SILENCE_THRESHOLD = 500
    SILENCE_DURATION = 1.5  # seconds of silence to trigger processing
    
    def __init__(self):
        if not LOCAL_AVAILABLE:
            raise RuntimeError("Local agent dependencies not installed")
        
        self.stt_model = get_stt_model()
        self.tts_model = get_tts_model()
        self.conversation_history = []
        self.is_running = False
        self.audio = pyaudio.PyAudio()
        self.input_stream = None
        self.output_stream = None
    
    def call_name_mcp(self, name_query: str) -> dict:
        """Call the MCP tool synchronously."""
        import requests
        try:
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "identify_users", "arguments": {"name_query": name_query}}
            }
            response = requests.post(MCP_SERVER_URL, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            
            if "result" in result and "content" in result["result"]:
                content = result["result"]["content"]
                if content and len(content) > 0 and "text" in content[0]:
                    matches = json.loads(content[0]["text"])
                    return {"matches": matches}
            return {"matches": []}
        except Exception as e:
            print(f"MCP error: {e}")
            return {"matches": []}
    
    def process_with_llm(self, transcript: str) -> str:
        """Process user input through local LLM."""
        import re
        
        self.conversation_history.append({"role": "user", "content": transcript})
        messages = [{"role": "system", "content": LOCAL_SYSTEM_PROMPT}] + self.conversation_history
        
        response = chat(model="gemma3:4b", messages=messages, options={"num_predict": 300})
        response_text = response["message"]["content"]
        
        # Check for tool call
        pattern = r'\{\s*"tool_call"\s*:\s*"name_mcp"\s*,\s*"name_query"\s*:\s*"([^"]+)"\s*\}'
        match = re.search(pattern, response_text)
        
        if match:
            name_query = match.group(1)
            print(f"🔧 Calling tool: identify_users({name_query})")
            tool_result = self.call_name_mcp(name_query)
            print(f"📋 Tool result: {tool_result}")
            
            self.conversation_history.append({"role": "assistant", "content": response_text})
            self.conversation_history.append({
                "role": "user",
                "content": f"[Tool Result]: {json.dumps(tool_result)}"
            })
            
            messages = [{"role": "system", "content": LOCAL_SYSTEM_PROMPT}] + self.conversation_history
            follow_up = chat(model="gemma3:4b", messages=messages, options={"num_predict": 300})
            response_text = follow_up["message"]["content"]
        
        # Clean JSON from response
        response_text = re.sub(r'\{[^{}]*"tool_call"[^{}]*\}', '', response_text)
        response_text = re.sub(r'\s+', ' ', response_text).strip()
        
        self.conversation_history.append({"role": "assistant", "content": response_text})
        
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]
        
        return response_text
    
    def _setup_audio(self):
        """Initialize audio streams."""
        import numpy as np
        
        input_kwargs = {
            "format": FORMAT,
            "channels": CHANNELS,
            "rate": self.LOCAL_SAMPLE_RATE,
            "input": True,
            "frames_per_buffer": self.LOCAL_CHUNK_SIZE
        }
        if INPUT_DEVICE_INDEX is not None:
            input_kwargs["input_device_index"] = INPUT_DEVICE_INDEX
        
        self.input_stream = self.audio.open(**input_kwargs)
        
        # Output at 24kHz for Kokoro TTS
        output_kwargs = {
            "format": FORMAT,
            "channels": CHANNELS,
            "rate": 24000,
            "output": True,
            "frames_per_buffer": self.LOCAL_CHUNK_SIZE
        }
        if OUTPUT_DEVICE_INDEX is not None:
            output_kwargs["output_device_index"] = OUTPUT_DEVICE_INDEX
        
        self.output_stream = self.audio.open(**output_kwargs)
        print("✅ Audio streams initialized")
    
    def _cleanup_audio(self):
        """Clean up audio resources."""
        self.is_running = False
        if self.input_stream:
            self.input_stream.stop_stream()
            self.input_stream.close()
        if self.output_stream:
            self.output_stream.stop_stream()
            self.output_stream.close()
        self.audio.terminate()
    
    def _record_until_silence(self) -> tuple:
        """Record audio until silence is detected. Returns (sample_rate, audio_data)."""
        import numpy as np
        
        frames = []
        silent_chunks = 0
        chunks_for_silence = int(self.SILENCE_DURATION * self.LOCAL_SAMPLE_RATE / self.LOCAL_CHUNK_SIZE)
        
        while self.is_running:
            try:
                data = self.input_stream.read(self.LOCAL_CHUNK_SIZE, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16)
                frames.append(audio_chunk)
                
                # Check for silence
                amplitude = np.abs(audio_chunk).mean()
                if amplitude < self.SILENCE_THRESHOLD:
                    silent_chunks += 1
                else:
                    silent_chunks = 0
                
                # If enough silence and we have some audio, stop recording
                if silent_chunks >= chunks_for_silence and len(frames) > chunks_for_silence:
                    break
                    
            except Exception as e:
                print(f"Recording error: {e}")
                break
        
        if frames:
            audio_data = np.concatenate(frames)
            return (self.LOCAL_SAMPLE_RATE, audio_data)
        return None
    
    def _play_audio(self, audio_generator):
        """Play audio from TTS generator."""
        for chunk in audio_generator:
            if isinstance(chunk, tuple):
                sample_rate, data = chunk
                self.output_stream.write(data.tobytes())
            else:
                self.output_stream.write(chunk)
    
    def start(self):
        """Start the local agent in terminal mode."""
        print("\n🏠 Starting Local Voice Agent (Fallback Mode)...")
        print("Using Ollama + Kokoro TTS (Terminal Mode)")
        print("=" * 50)
        
        self._setup_audio()
        self.is_running = True
        
        print("\n🎤 Speak now! Press Ctrl+C to exit.\n")
        
        try:
            while self.is_running:
                # Record until silence
                audio = self._record_until_silence()
                
                if audio is None:
                    continue
                
                # Transcribe
                transcript = self.stt_model.stt(audio)
                if not transcript or transcript.strip() == "":
                    continue
                
                print(f"🎤 You: {transcript}")
                
                # Process with LLM
                response = self.process_with_llm(transcript)
                print(f"🤖 Assistant: {response}")
                
                # Speak response
                self._play_audio(self.tts_model.stream_tts_sync(response))
                
        except KeyboardInterrupt:
            print("\n\n👋 Shutting down...")
        finally:
            self._cleanup_audio()


class FailoverVoiceAgent:
    """Voice agent with automatic failover from realtime to local."""
    
    def __init__(self):
        self.mode = "realtime"  # or "local"
        self.mcp = MCPClient(MCP_SERVER_URL)
        self.switch_to_local = False
    
    def on_realtime_failure(self, error: str):
        """Handle realtime agent failure."""
        print(f"\n⚠️  Realtime agent failed: {error}")
        self.switch_to_local = True
    
    async def run(self):
        """Run the voice agent with failover."""
        print("=" * 60)
        print("🎙️  Voice Agent with Automatic Failover")
        print("=" * 60)
        print("Primary: OpenAI Realtime API")
        print("Backup:  Local Ollama + Kokoro TTS")
        print("=" * 60)
        
        # Check if OpenAI API key is available
        if not os.getenv("OPENAI_API_KEY"):
            print("\n⚠️  No OPENAI_API_KEY - starting in local mode")
            self._start_local()
            return
        
        # Try realtime first
        try:
            print("\n🔄 Testing internet connectivity...")
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.get("https://api.openai.com")
            print("✅ Internet connected")
            
            realtime = RealtimeAgent(self.mcp)
            realtime.set_failure_callback(self.on_realtime_failure)
            
            await realtime.start()
            
        except httpx.ConnectError:
            print("\n❌ No internet connection")
            self.switch_to_local = True
        except httpx.TimeoutException:
            print("\n❌ Connection timeout")
            self.switch_to_local = True
        except KeyboardInterrupt:
            print("\n\n👋 Shutting down...")
            return
        except Exception as e:
            print(f"\n❌ Realtime failed: {e}")
            self.switch_to_local = True
        
        # Fallback to local
        if self.switch_to_local:
            self._start_local()
    
    def _start_local(self):
        """Start the local fallback agent."""
        if not LOCAL_AVAILABLE:
            print("\n❌ Local agent not available. Install: pip install fastrtc ollama")
            sys.exit(1)
        
        print("\n🔄 Switching to local fallback agent...")
        time.sleep(1)
        
        local = LocalAgent()
        local.start()


async def main():
    agent = FailoverVoiceAgent()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
