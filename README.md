## Development and Deployment of a 'Chat with LLM' Application Using the Gradio Blocks Framework

### AIM:
To design and deploy a "Chat with LLM" application by leveraging the Gradio Blocks UI framework to create an interactive interface for seamless user interaction with a large language model.

### PROBLEM STATEMENT:
Interacting with Large Language Models (LLMs) solely through command-line scripts or raw API calls is inconvenient for end users and makes parameter tuning (such as controlling output token length) difficult. There is a need for an interactive web application that accepts natural-language prompts, lets users adjust generation length dynamically, and displays the LLM's generated response in real time.
### DESIGN STEPS:
STEP 1: Environment Setup and Authentication
Install the required libraries (gradio, transformers, torch) and import AutoTokenizer, AutoModelForCausalLM, gradio, and getpass. Prompt securely for the Hugging Face API token (hf_api_key) using getpass() so credentials remain masked.

STEP 2: LLM Loading and Text Generation Function
Load the pre-trained Qwen/Qwen2.5-0.5B-Instruct tokenizer and causal language model using the Hugging Face token. Implement generate(input, slider) to tokenize the user prompt, run model.generate() with max_new_tokens=int(slider) and sampling (temperature=0.7), and decode only the newly generated tokens.

STEP 3: Gradio Interface Construction and Deployment
Close any previously running Gradio server with gr.close_all(), build a gr.Interface containing a Prompt textbox, a Max new tokens slider (1 to 1024, default 20), and a Completion output textbox with sample prompts (examples), then launch the web app using demo.launch(share=True).

### PROGRAM:
```
import os
import gradio as gr
import requests
from dotenv import load_dotenv, find_dotenv
from text_generation import Client
load_dotenv(find_dotenv())

hf_api_key = os.environ["HF_API_KEY"]
api_url = os.environ["HF_API_FALCOM_BASE"]
client = Client(
    api_url,
    headers={"Authorization": f"Basic {hf_api_key}"},
    timeout=120
)
def format_chat_prompt(message, history, instruction):

    prompt = f"System: {instruction}\n"

    for user, assistant in history:
        prompt += f"User: {user}\nAssistant: {assistant}\n"

    prompt += f"User: {message}\nAssistant:"

    return prompt
def respond(message, history, instruction, temperature):

    if not message.strip():
        yield "", history
        return

    prompt = format_chat_prompt(message, history, instruction)

    history = history + [[message, ""]]

    response_text = ""

    stream = client.generate_stream(
        prompt,
        max_new_tokens=512,
        stop_sequences=["\nUser:", "<|endoftext|>"],
        temperature=temperature
    )

    for response in stream:

        if response.details:
            break

        response_text += response.token.text
        history[-1][1] = response_text

        yield "", history
with gr.Blocks(title="Chat with LLM") as demo:

    gr.Markdown("# Chat with LLM")
    gr.Markdown("Interact with a Large Language Model.")

    chatbot = gr.Chatbot(height=350)

    msg = gr.Textbox(
        label="Enter your message",
        placeholder="Ask me anything..."
    )

    with gr.Accordion("Advanced Options", open=False):

        system = gr.Textbox(
            label="System Message",
            lines=3,
            value="You are a helpful and honest AI assistant."
        )

        temperature = gr.Slider(
            minimum=0.1,
            maximum=1.0,
            value=0.7,
            step=0.1,
            label="Temperature"
        )

    with gr.Row():

        submit = gr.Button("Submit")
        clear = gr.ClearButton(
            [msg, chatbot],
            value="Clear Chat"
        )

    submit.click(
        respond,
        inputs=[msg, chatbot, system, temperature],
        outputs=[msg, chatbot]
    )

    msg.submit(
        respond,
        inputs=[msg, chatbot, system, temperature],
        outputs=[msg, chatbot]
    )
gr.close_all()

demo.queue().launch(
    share=True,
    server_port=int(os.environ.get("PORT4", 7860))
)
```
### OUTPUT:
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/ceab2171-7bc9-4a83-9e84-5e94b4094025" />

### RESULT:
Thus, the Text Generation / Chat with LLM prototype using Qwen/Qwen2.5-0.5B-Instruct and the Gradio framework (EX08.ipynb) was successfully implemented, executed, and verified.
