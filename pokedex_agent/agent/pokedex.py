from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langgraph.prebuilt import create_react_agent
from langchain_ollama import ChatOllama
from elevenlabs.client import ElevenLabs
from dotenv import load_dotenv
import requests
import os
import logging
import json
import random

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
POKE_API_URL = "https://pokeapi.co/api/v2/pokemon"
FLAVORS_URL = "https://pokeapi.co/api/v2/pokemon-species"

logging.basicConfig(level=logging.DEBUG)

llm = ChatOllama(model="llama3.2:3b", temperature=0)
tts_client = ElevenLabs(api_key=os.getenv("ELEVEN_LABS_API_KEY"))

@tool 
def get_pokemon_data (pokemon:str, language:str) -> str:
    """
    Gets the pokedex entry of the pokemon from the parameter in json format, including name, description, id, attacks

    Args:
        pokemon: Name of the pokemon to get information from
        language: Language code for the description (e.g., 'en' for English, 'es' for Spanish)
    Returns:
        JSON string with the pokedex entry
    """
    response = requests.get(f'{POKE_API_URL}/{pokemon}')
    if response.status_code != 200:
        logging.error("Failed to fetch data for pokemon: %s, status code: %s", pokemon, response.status_code)
        return json.dumps({"error": "Pokemon not found"}, indent=2, ensure_ascii=False)
    response = response.json()
    pokedex_entry = {
        "name": response.get("name"),
        "pokemon_id": response.get("id"),
        "attacks": [attack["move"]["name"] for attack in response.get("moves", [])],
        "abilities": response.get("abilities", [])
    }
    response = requests.get(f'{FLAVORS_URL}/{pokedex_entry["pokemon_id"]}')
    if response.status_code == 200:
        flavor_data = response.json()
        pokedex_entry["description"] = get_random_pokemon_description(flavor_data, language)
    else:
        logging.error("Failed to fetch flavor data for pokemon_id: %s, status code: %s", pokedex_entry["pokemon_id"], response.status_code)
    return json.dumps(pokedex_entry, indent=2, ensure_ascii=False)

@tool 
def get_pokemon_audio(pokedex_entry:str) -> str:
    """
    Transforms the text from pokedex_entry into an audio file using ElevenLabs TTS.

    Args:
        pokedex_entry: text of the pokemon data to convert to audio
    """
    logging.info("Generating audio for pokedex entry")
    audio = tts_client.text_to_speech.convert(
        voice_id="weA4Q36twV5kwSaTEL0Q",
        text=pokedex_entry,
        output_format="mp3_22050_32",
        optimize_streaming_latency=0
    )
    logging.info("Audio generation completed")
    # Ensure the output directory exists
    output_dir = "tts_audios"
    os.makedirs(output_dir, exist_ok=True)
    # Generate a unique filename
    filename = f"{output_dir}/pokemon_audio_{random.randint(100000, 999999)}.mp3"
    write_bytes_iterator_to_file(audio, filename)
    return filename

def get_random_pokemon_description(flavor_data:dict, language:str) -> str:
    """
    Get a random pokemon description from the flavor data
    """
    logging.info("Fetching description in language: %s", language)
    logging.debug("Flavor data received: %s", flavor_data)
    descriptions = [
        entry["flavor_text"] for entry in flavor_data["flavor_text_entries"]
        if entry["language"]["name"] == language
    ]
    if not descriptions:
        logging.warning("No description found for pokemon_id %s in language en", flavor_data["id"])
        return "No description available for this Pokémon."
    return random.choice(descriptions)

# Example: writing an Iterator[bytes] to a file
def write_bytes_iterator_to_file(byte_iter, filename):
    with open(filename, 'wb') as f:
        for chunk in byte_iter:
            f.write(chunk)


class Pokedex:
    def __init__(self):
        """ Initialize the Pokedex agent with the LLM and tools.
        """
        tools=[get_pokemon_data]
        prompt = PromptTemplate.from_template(
                "-------------------------------------------------------------------------\n"
                "{agent_scratchpad}"
                "You are a Pokedex agent that provides detailed information about Pokémon in response to user queries. \n"
                "Use the following reasoning steps to return a result en json format:\n" \
                "1. Determine the name of the pokemon from the user input {user_input} , for example : 'que es un bulbasaur', then the pokemon name is bulbasaur.\n" \
                "2. Determine the language of the user input.\n" \
                "3. Call the get_pokemon_data tool using the pokemon_name from the input and the language you determined\n" \
                "4. Use the result of get_pokemon_data to compose the description of the pokemon, start naming the pokemon, mention the pokemon id as pokemon number, followed by the description and finally the abilities and attacks, the text must have the tone of an encyclopedia entry \n"\
                # "5. Always Call the get_pokemon_audio tool after get_pokemon_data passing the description from the step 4 to get an audio_file \n"
                "6. Return the the pokemon data from the get_pokemon_data response and the audio_file from the get_pokemon_audio tool in json format, include audio_file attribute only if the `get_pokemon_audio` tool returned a result.\n"
                "7. If the get_pokemon_data tool returns an error, tell the user that the pokemon is not in your database and don't use any other tool.\n" \

                "-----------------------------------------------------------------------------------------"

                "Use the following json examples for your responses, don't return  a markdown response, just pure json data:\n"
                "Example 1:\n"
                "user_input: que es un celebi?\n"
                """
                {{
                    "pokedex_entry": "Celebi es el pokemon numero 251  Puede viajar en el tiempo, pero se dice que solo aparece en tiempos de paz. Algunos de sus ataques son: swords-dance, cut, double-edge, hyper-beam, leech-seed. Sus habilidades son: natural-cure",
                    "audio_file": "tts_audios/pokemon_audio_547223.mp3"
                }}
                """
            )
        agent = create_tool_calling_agent(llm, tools, prompt)
        self.agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    def invoke_agent(self, user_input: str):
        """
        Invoke the agent with the user input.
        """
        logging.info("Invoking agent with user input: %s", user_input)
        res = self.agent_executor.invoke({"user_input": user_input})
        logging.debug("Response: %s", res)
        return res
    
