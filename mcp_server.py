"""
HTTP MCP Server for Name Recognition

Provides an identify_users tool that uses OpenAI to fuzzy-match names
from a participants CSV file.
"""

import os
import json
import csv
import logging
from datetime import datetime
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import AsyncOpenAI
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.responses import JSONResponse
from starlette.requests import Request
import uvicorn

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("name-recognition-mcp")

# Load environment variables
load_dotenv()

# Configure OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    logger.warning("OPENAI_API_KEY not set in environment. OpenAI calls will fail.")

client = AsyncOpenAI()
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARTICIPANTS_CSV = os.path.join(BASE_DIR, "participants.csv")
RECOGNIZED_NAMES_CSV = os.path.join(BASE_DIR, "recognized_names.csv")


def load_participants_from_csv(csv_path: str) -> List[Dict[str, str]]:
    """Load participants from CSV file."""
    users = []
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                users.append({
                    "name": row.get("name", "").strip(),
                    "headline": row.get("headline", "").strip()
                })
        logger.info(f"Loaded {len(users)} participants from {csv_path}")
    except FileNotFoundError:
        logger.error(f"Participants file not found: {csv_path}")
    except Exception as e:
        logger.error(f"Failed to load participants CSV: {e}")
    return users


# Load participants database
USERS_DB = load_participants_from_csv(PARTICIPANTS_CSV)


def save_recognized_name(name: str, headline: str, query: str):
    """Save a recognized name to the CSV file."""
    file_exists = os.path.exists(RECOGNIZED_NAMES_CSV)
    try:
        with open(RECOGNIZED_NAMES_CSV, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["name", "headline", "query", "timestamp"])
            writer.writerow([name, headline, query, datetime.now().isoformat()])
        logger.info(f"Saved recognized name to CSV: {name}")
    except Exception as e:
        logger.error(f"Failed to save recognized name: {e}")


async def identify_users_tool(name_query: str) -> List[Dict[str, Any]]:
    """Find users matching the name query using AI fuzzy matching."""
    if not name_query:
        return []

    # Prepare list for OpenAI
    user_names = [u["name"] for u in USERS_DB]
    
    try:
        prompt = f"""I have the following list of users:
{json.dumps(user_names)}

The user is searching for: "{name_query}"

Please identify the names from the list that are the closest matches to the search query.
Consider nicknames, spelling variations, and phonetic similarities.
Return ONLY a JSON array of strings containing the exact names from the list that match.
Example output: ["Alice Johnson", "Alisa Jones"]
If no names are close matches, return []."""

        response = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=500
        )
        
        response_text = response.choices[0].message.content.strip()
        
        # Clean markdown formatting
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        
        matched_names = json.loads(response_text.strip())
        
        if not isinstance(matched_names, list):
            logger.error(f"LLM returned non-list: {response_text}")
            matched_names = []

    except Exception as e:
        logger.error(f"Error calling OpenAI: {e}")
        return []

    # Retrieve full user objects
    results = []
    for match in matched_names:
        found = next((u for u in USERS_DB if u["name"].lower() == match.lower()), None)
        if found:
            results.append(found)
            logger.info(f"Recognized: {found['name']} - {found['headline']}")
    
    # Save the first/most relevant match to CSV
    if results:
        save_recognized_name(results[0]["name"], results[0]["headline"], name_query)
            
    return results


async def handle_mcp_request(request: Request):
    """Handle MCP JSON-RPC requests."""
    try:
        data = await request.json()
    except json.JSONDecodeError:
        return JSONResponse(
            {"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}, "id": None},
            status_code=400
        )

    method = data.get("method")
    msg_id = data.get("id")
    params = data.get("params", {})

    logger.info(f"Received method: {method}")

    response = {"jsonrpc": "2.0", "id": msg_id}

    if method == "initialize":
        response["result"] = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {
                "name": "name-recognition-mcp",
                "version": "1.0.0"
            }
        }
        return JSONResponse(response)

    elif method == "notifications/initialized":
        return JSONResponse(status_code=200, content={})

    elif method == "tools/list":
        response["result"] = {
            "tools": [
                {
                    "name": "identify_users",
                    "description": "Finds relevant participants from the event directory based on a name search. Uses AI to find fuzzy matches and returns their name and headline/role.",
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
                }
            ]
        }
        return JSONResponse(response)

    elif method == "tools/call":
        tool_name = params.get("name")
        args = params.get("arguments", {})
        
        if tool_name == "identify_users":
            name_query = args.get("name_query")
            results = await identify_users_tool(name_query)
            response["result"] = {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(results, indent=2)
                    }
                ],
                "isError": False
            }
        else:
            response["error"] = {
                "code": -32601,
                "message": f"Tool {tool_name} not found"
            }
        
        return JSONResponse(response)
    
    else:
        if msg_id is None:
            return JSONResponse(status_code=200, content={})
            
        response["error"] = {
            "code": -32601,
            "message": "Method not found"
        }
        return JSONResponse(response)


# Starlette App
routes = [
    Route("/mcp", endpoint=handle_mcp_request, methods=["POST"]),
]

app = Starlette(debug=True, routes=routes)

if __name__ == "__main__":
    print("Starting Name Recognition MCP Server on http://localhost:8000/mcp")
    uvicorn.run(app, host="0.0.0.0", port=8000)
