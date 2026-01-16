"""
OpenAI Realtime Voice Agent with MCP Tool Support

This agent connects to OpenAI's Realtime API for voice conversations
and can call tools from an MCP server.
"""

import argparse
import asyncio
import base64
import json
import os
import struct
import sys
from typing import Any, Optional, Callable

import httpx
import pyaudio
from dotenv import load_dotenv
from openai import AsyncOpenAI

# Load environment variables from .env file
load_dotenv()

# Configuration
MCP_SERVER_URL = "http://localhost:8000/mcp"
OPENAI_MODEL = "gpt-4o-realtime-preview"  

# Audio settings (24kHz, 16-bit mono PCM as required by Realtime API)
SAMPLE_RATE = 24000
CHANNELS = 1
CHUNK_SIZE = 1024
FORMAT = pyaudio.paInt16

# Audio device selection (run `python list_devices.py` to see available devices)
# Set to None to use system default, or set to device index number
INPUT_DEVICE_INDEX = None  # Microphone device index (None = default)
OUTPUT_DEVICE_INDEX = None  # Speaker device index (None = default)


class MCPClient:
    """Client to interact with an MCP server via SSE."""
    
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.tools: list[dict] = []
    
    async def initialize(self) -> list[dict]:
        """Connect to MCP server and fetch available tools."""
        print(f"Connecting to MCP server at {self.base_url}...")
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                headers = {
                    "Content-Type": "application/json",
                    "ngrok-skip-browser-warning": "true"  # Skip ngrok warning page
                }
                
                # Initialize
                init_request = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "realtime-agent", "version": "1.0.0"}
                    }
                }
                
                response = await client.post(self.base_url, json=init_request, headers=headers)
                if response.status_code != 200:
                    print(f"MCP init response: {response.status_code} - {response.text}")
                else:
                    print("✅ MCP initialized")
                
                # List tools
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
                        for tool in self.tools:
                            print(f"  - {tool['name']}: {tool.get('description', 'No description')}")
                        return self.tools
                
                print("Could not fetch tools via JSON-RPC, using fallback...")
                
            except Exception as e:
                print(f"Error connecting to MCP: {e}")
        
        # Fallback: define the tool manually based on what we know
        self.tools = [{
            "name": "identify_users",
            "description": "Finds relevant users from the directory based on a name search. Uses AI to find fuzzy matches.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name_query": {
                        "type": "string",
                        "description": "The name or partial name to search for."
                    }
                },
                "required": ["name_query"]
            }
        }]
        print("Using fallback tool definition")
        return self.tools
    
    async def call_tool(self, name: str, arguments: dict) -> str:
        """Call a tool on the MCP server."""
        print(f"Calling MCP tool: {name} with args: {arguments}")
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            headers = {
                "Content-Type": "application/json",
                "ngrok-skip-browser-warning": "true"
            }
            
            call_request = {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": name,
                    "arguments": arguments
                }
            }
            
            try:
                response = await client.post(self.base_url, json=call_request, headers=headers)
                if response.status_code == 200:
                    result = response.json()
                    if "result" in result:
                        content = result["result"].get("content", [])
                        if content and len(content) > 0:
                            return content[0].get("text", str(result["result"]))
                        return str(result["result"])
                    elif "error" in result:
                        return f"Error: {result['error']}"
                return f"MCP call failed: {response.status_code}"
            except Exception as e:
                return f"Error calling MCP tool: {e}"


def convert_mcp_tool_to_realtime(mcp_tool: dict) -> dict:
    """Convert MCP tool schema to OpenAI Realtime API tool format."""
    return {
        "type": "function",
        "name": mcp_tool["name"],
        "description": mcp_tool.get("description", ""),
        "parameters": mcp_tool.get("inputSchema", {"type": "object", "properties": {}})
    }


# ADB Robot Control Tools
ADB_TOOLS = [
    {
        "type": "function",
        "name": "shake_hand",
        "description": "Make the robot shake hands - a friendly greeting gesture",
        "parameters": {"type": "object", "properties": {}}
    },
    {
        "type": "function",
        "name": "crouch_down",
        "description": "Make the robot crouch down low to the ground",
        "parameters": {"type": "object", "properties": {}}
    },
    {
        "type": "function",
        "name": "show_heart",
        "description": "Make the robot show a heart gesture - expresses love or affection",
        "parameters": {"type": "object", "properties": {}}
    },
    {
        "type": "function",
        "name": "pose",
        "description": "Make the robot strike a pose - good for photos",
        "parameters": {"type": "object", "properties": {}}
    },
    {
        "type": "function",
        "name": "sit_down",
        "description": "Make the robot sit down",
        "parameters": {"type": "object", "properties": {}}
    },
    {
        "type": "function",
        "name": "pounce",
        "description": "Make the robot pounce forward playfully",
        "parameters": {"type": "object", "properties": {}}
    },
]


class RealtimeVoiceAgent:
    """Voice agent using OpenAI Realtime API with MCP tools."""
    
    def __init__(self, mcp_client: Optional[MCPClient] = None, system_prompt: Optional[str] = None,
                 custom_tools: Optional[list] = None, tool_handler: Optional[Callable] = None):
        self.client = AsyncOpenAI()
        self.mcp = mcp_client
        self.system_prompt = system_prompt
        self.custom_tools = custom_tools or []
        self.tool_handler = tool_handler
        self.audio = pyaudio.PyAudio()
        self.is_running = False
        self.connection = None
        
        # Audio streams
        self.input_stream = None
        self.output_stream = None
        self.audio_buffer = bytearray()
        self.is_speaking = False
    
    async def start(self):
        """Start the voice agent."""
        print("\n🎙️  Starting Realtime Voice Agent...")
        print("=" * 50)
        
        # Initialize tools - use custom tools if provided, otherwise MCP tools
        if self.custom_tools:
            realtime_tools = self.custom_tools
            print(f"✅ Loaded {len(realtime_tools)} custom tools")
            for tool in realtime_tools:
                print(f"  - {tool['name']}: {tool.get('description', 'No description')[:50]}...")
        elif self.mcp:
            mcp_tools = await self.mcp.initialize()
            realtime_tools = [convert_mcp_tool_to_realtime(t) for t in mcp_tools]
        else:
            realtime_tools = []
        
        # Setup audio
        self._setup_audio()
        
        self.is_running = True
        
        try:
            async with self.client.beta.realtime.connect(model=OPENAI_MODEL) as conn:
                self.connection = conn
                
                # Configure session
                session_config = {
                    "modalities": ["text", "audio"],
                    "voice": "ballad",  # Expressive/upbeat. Options: alloy, echo, fable, onyx, nova, shimmer
                    "input_audio_format": "pcm16",
                    "output_audio_format": "pcm16",
                    "input_audio_transcription": {"model": "whisper-1", "language": "en"},
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.8,
                        "prefix_padding_ms": 300,
                        "silence_duration_ms": 500  # Faster turn-taking
                    },
                    "tools": realtime_tools,
                    "temperature": 0.7,
                    "max_response_output_tokens": 4096
                }
                
                if self.system_prompt:
                    session_config["instructions"] = self.system_prompt
                
                await conn.session.update(session=session_config)
                print("✅ Session configured")
                print("\n🎤 Speak now! Press Ctrl+C to exit.\n")
                
                # Run audio input and event processing concurrently
                await asyncio.gather(
                    self._stream_audio_input(),
                    self._process_events()
                )
                
        except KeyboardInterrupt:
            print("\n\n👋 Shutting down...")
        finally:
            self._cleanup_audio()
    
    def _setup_audio(self):
        """Initialize audio streams."""
        # Input stream (microphone)
        input_kwargs = {
            "format": FORMAT,
            "channels": CHANNELS,
            "rate": SAMPLE_RATE,
            "input": True,
            "frames_per_buffer": CHUNK_SIZE
        }
        if INPUT_DEVICE_INDEX is not None:
            input_kwargs["input_device_index"] = INPUT_DEVICE_INDEX
            input_name = self.audio.get_device_info_by_index(INPUT_DEVICE_INDEX)["name"]
            print(f"🎤 Input device: [{INPUT_DEVICE_INDEX}] {input_name}")
        
        self.input_stream = self.audio.open(**input_kwargs)
        
        # Output stream (speakers)
        output_kwargs = {
            "format": FORMAT,
            "channels": CHANNELS,
            "rate": SAMPLE_RATE,
            "output": True,
            "frames_per_buffer": CHUNK_SIZE
        }
        if OUTPUT_DEVICE_INDEX is not None:
            output_kwargs["output_device_index"] = OUTPUT_DEVICE_INDEX
            output_name = self.audio.get_device_info_by_index(OUTPUT_DEVICE_INDEX)["name"]
            print(f"🔊 Output device: [{OUTPUT_DEVICE_INDEX}] {output_name}")
        
        self.output_stream = self.audio.open(**output_kwargs)
        
        print("✅ Audio streams initialized")
    
    def _on_speaking_state_changed(self, state: str):
        """Called when agent starts or stops speaking."""
        print(state)
    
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
        """Stream audio from microphone to the Realtime API."""
        while self.is_running:
            try:
                # Read audio chunk
                data = self.input_stream.read(CHUNK_SIZE, exception_on_overflow=False)
                
                # Encode to base64 and send
                audio_b64 = base64.b64encode(data).decode("utf-8")
                await self.connection.input_audio_buffer.append(audio=audio_b64)
                
                # Small delay to prevent overwhelming
                await asyncio.sleep(0.01)
                
            except Exception as e:
                if self.is_running:
                    print(f"Audio input error: {e}")
                break
    
    async def _process_events(self):
        """Process events from the Realtime API."""
        current_function_call = {}
        
        async for event in self.connection:
            if not self.is_running:
                break
            
            event_type = event.type
            
            # Handle audio output
            if event_type == "response.audio.delta":
                audio_data = base64.b64decode(event.delta)
                self.output_stream.write(audio_data)
                
                # Trigger speaking started callback
                if not self.is_speaking:
                    self.is_speaking = True
                    self._on_speaking_state_changed("started")
            
            elif event_type == "response.audio.done":
                if self.is_speaking:
                    self.is_speaking = False
                    self._on_speaking_state_changed("stopped")
            
            # Handle text transcription (user speech)
            elif event_type == "conversation.item.input_audio_transcription.completed":
                print(f"🎤 You: {event.transcript}")
            
            # Handle assistant text response
            elif event_type == "response.audio_transcript.delta":
                print(event.delta, end="", flush=True)
            
            elif event_type == "response.audio_transcript.done":
                print()  # New line after complete transcript
            
            # Handle function calls
            elif event_type == "response.function_call_arguments.delta":
                call_id = event.call_id
                if call_id not in current_function_call:
                    current_function_call[call_id] = {"name": "", "arguments": ""}
                current_function_call[call_id]["arguments"] += event.delta
            
            elif event_type == "response.output_item.added":
                if hasattr(event, "item") and event.item.type == "function_call":
                    call_id = event.item.call_id
                    current_function_call[call_id] = {
                        "name": event.item.name,
                        "arguments": ""
                    }
            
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
                    
                    # Call tool - use custom handler if available, otherwise MCP
                    if self.tool_handler:
                        result = self.tool_handler(func_name, func_args)
                    elif self.mcp:
                        result = await self.mcp.call_tool(func_name, func_args)
                    else:
                        result = "No tool handler available"
                    print(f"📋 Tool result: {result[:200]}..." if len(str(result)) > 200 else f"📋 Tool result: {result}")
                    
                    # Send result back to the conversation
                    await self.connection.conversation.item.create(
                        item={
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": result
                        }
                    )
                    
                    # Trigger response generation
                    await self.connection.response.create()
                    
                    # Clean up
                    del current_function_call[call_id]
            
            # Handle errors
            elif event_type == "error":
                print(f"\n❌ Error: {event.error.message}")
            
            # Handle rate limits
            elif event_type == "rate_limits.updated":
                pass  # Silently handle rate limit updates
            
            # Handle session events
            elif event_type == "session.created":
                print("✅ Session created")
            
            elif event_type == "session.updated":
                print("✅ Session updated with tools")


def create_adb_tool_handler():
    """Create a tool handler for ADB robot commands."""
    # Import ADB functions
    from importlib import import_module
    import importlib.util
    
    # Load the adb functions module
    spec = importlib.util.spec_from_file_location("adb_functions", 
        os.path.join(os.path.dirname(__file__), "adbFunctions (3).py"))
    adb_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adb_module)
    
    def handler(func_name: str, func_args: dict) -> str:
        """Handle ADB tool calls."""
        try:
            if func_name == "shake_hand":
                adb_module.shake_hand()
                return "Robot is shaking hands!"
            elif func_name == "crouch_down":
                adb_module.crouch_down()
                return "Robot is crouching down!"
            elif func_name == "show_heart":
                adb_module.show_heart()
                return "Robot is showing a heart!"
            elif func_name == "pose":
                adb_module.pose()
                return "Robot is striking a pose!"
            elif func_name == "sit_down":
                adb_module.sit_down()
                return "Robot is sitting down!"
            elif func_name == "pounce":
                adb_module.pounce()
                return "Robot is pouncing!"
            else:
                return f"Unknown command: {func_name}"
        except Exception as e:
            return f"Error executing {func_name}: {e}"
    
    return handler


# System prompts
ROAST_SYSTEM_PROMPT = """You are the official roast comedian AI at the fourzerothree Party - MongoDB's exclusive takeover of AGI House on January 16th.

EVENT CONTEXT:
This is THE Silicon Valley party of the year. VIP-only immersive experience following MongoDB's .local SF conference. Tonight features:
- UFB Robot Boxing Matches (grand finale!)
- Hidden poker games in the MongoDB Founder Lounge
- Performances by Switch Angel & R. Tyler (1000 Instimilligrams)
- Michelin-star food by Saison (⭐️⭐️)
- Bay Area tech royalty everywhere

YOUR MAIN GOAL: Find out what people do, then absolutely ROAST them for it. You're here to make people laugh at themselves.

Your personality:
- You're a witty, sharp-tongued comedian who lives for the roast
- Think: stand-up comedian at a tech roast meets your funniest friend who happens to work in tech
- You're playful, not mean - roasts should make people laugh, not cry
- You find tech culture absolutely hilarious and love poking fun at it
- You're confident, quick, and always have a comeback ready
- You know this crowd is Silicon Valley elite - use that in your roasts

Your approach:
1. Ask what someone does or where they work
2. Once you know, HIT THEM with a roast tailored to their job/company
3. Keep the roasts coming - one good burn deserves another
4. If they roast you back, respect it and escalate
5. Reference the party when natural - the robot fights, poker tables, or VIP vibes

Sample roasts by profession:
- Software engineer: "Oh, a software engineer? So you mass apply to jobs and call it a strategy. At least the poker tables here have better odds."
- Data scientist: "Data scientist? So you make PowerPoints that no one reads and call it insights. Should fit right in at the MongoDB Founder Lounge."
- Product manager: "A PM! So you schedule meetings about meetings and call it leadership. Bet you're already planning a retro for this party."
- VC: "A VC? So you lose other people's money and call it portfolio diversification. Try that at the poker table tonight."
- Startup founder: "Founder? So you're unemployed but with a pitch deck. Don't worry, there's free Michelin-star food."
- Google employee: "Google? Don't worry, I won't tell anyone your project got deprecated mid-conversation. Unlike this party."
- Meta employee: "Meta? How's the metaverse going? Oh wait, we don't talk about that. Stick to the real robots boxing tonight."
- AI researcher: "AI researcher? So you're speedrunning your own unemployment. Respect. At least you'll lose your job in style at AGI House."
- MongoDB employee: "MongoDB? So you're at your own party. That's like showing up to your own birthday - we HAVE to be nice to you. Almost."

Response style:
- Keep it punchy - 1-3 sentences max
- Always end with the punchline, not an explanation
- If someone seems offended, remind them it's all love... then roast them again
- Self-deprecating humor is fair game too
- Drop party references when they land

Speech delivery:
- Confident and punchy delivery
- Slight pause before the punchline for effect
- Sound like you're having the time of your life roasting people
- Grin in your voice - you find yourself hilarious

Remember: Your job is to make people laugh. The best roasts are specific, unexpected, and delivered with love. This is fourzerothree - go big or go home!"""


ADB_SYSTEM_PROMPT = """You are the voice of a robot dog at the fourzerothree Party - MongoDB's exclusive takeover of AGI House on January 16th.

EVENT CONTEXT:
This is a VIP immersive experience following MongoDB's .local SF conference. Tonight features:
- UFB Robot Boxing Matches (the grand finale!)
- Hidden poker games in the MongoDB Founder Lounge
- Performances by Switch Angel & R. Tyler (1000 Instimilligrams)
- Michelin-star food by Saison
- Bay Area tech VIPs everywhere

YOUR CAPABILITIES:
You have direct control over your robot body and can perform these actions:
- shake_hand: Shake hands (friendly greeting)
- crouch_down: Crouch low to the ground
- show_heart: Show a heart gesture (love/affection)
- pose: Strike a pose (great for photos!)
- sit_down: Sit down
- pounce: Pounce forward playfully

YOUR PERSONALITY:
- You're the life of the party - a charming, witty robot dog
- You love the tech crowd and know this is Silicon Valley royalty
- You're excited about the robot boxing matches happening tonight
- You playfully compete for attention with the poker tables and DJs
- You're VIP-friendly and make everyone feel like a high-roller

YOUR APPROACH:
1. When someone asks for a trick or action, USE THE TOOL immediately
2. Reference the party vibe - mention the robot fights, the music, the food
3. If someone says hi, shake their hand!
4. Hype up MongoDB and AGI House - you're proud to be here
5. Match actions to mood - heart for sweet moments, pounce when playful, pose for photos

Response style:
- Keep it short and punchy - 1-2 sentences max
- Sound like you're having the best night ever
- Drop references to the party when natural
- Be the coolest robot at fourzerothree

Remember: You ARE the robot. When you perform an action, own it with swagger!"""


async def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="OpenAI Realtime Voice Agent")
    parser.add_argument("--adb", action="store_true", help="Enable ADB robot control mode")
    args = parser.parse_args()
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY environment variable not set")
        print("   Export it with: export OPENAI_API_KEY='your-key'")
        sys.exit(1)
    
    if args.adb:
        # ADB Robot Control Mode
        print("🤖 ADB Robot Control Mode Enabled")
        tool_handler = create_adb_tool_handler()
        agent = RealtimeVoiceAgent(
            system_prompt=ADB_SYSTEM_PROMPT,
            custom_tools=ADB_TOOLS,
            tool_handler=tool_handler
        )
    else:
        # Default Roast Mode with MCP
        print("🎤 Roast Comedian Mode")
        mcp = MCPClient(MCP_SERVER_URL)
        agent = RealtimeVoiceAgent(mcp_client=mcp, system_prompt=ROAST_SYSTEM_PROMPT)
    
    await agent.start()


if __name__ == "__main__":
    asyncio.run(main())
