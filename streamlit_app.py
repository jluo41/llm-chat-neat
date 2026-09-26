import streamlit as st
import requests
import json

# Set page config
st.set_page_config(
    page_title="Text Generation App",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load secrets (API keys and endpoints are pre-configured)
try:
    OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]
    GPT1_ENDPOINT = st.secrets["GPT1_ENDPOINT"]
    GPT2_ENDPOINT = st.secrets["GPT2_ENDPOINT"]
except Exception as e:
    st.error("⚠️ Configuration error: API keys not found. Please contact the administrator.")
    st.stop()

# Title and description
st.title("Text Generation App")
st.markdown("Generate text completions using OpenAI or Hugging Face models")

# Function to query Hugging Face API
def query_huggingface(payload, endpoint_url, api_token=None):
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json"
    }

    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"

    try:
        response = requests.post(
            endpoint_url,
            headers=headers,
            json=payload
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}

# Function to query OpenAI API using langchain
def query_openai(prompt, api_key, model_name="gpt-3.5-turbo", max_tokens=100, temperature=0.7):
    try:
        from langchain_openai import OpenAI, ChatOpenAI
        from langchain_core.messages import HumanMessage

        if model_name in ["gpt-3.5-turbo", "gpt-4", "gpt-4o"]:
            # Use chat model for GPT-3.5, GPT-4, and GPT-4o
            llm = ChatOpenAI(
                api_key=api_key,
                model=model_name,  # Note: use 'model' not 'model_name' for langchain_openai
                max_tokens=max_tokens,
                temperature=temperature
            )
            response = llm.invoke([HumanMessage(content=prompt)])
            return {"generated_text": response.content}
        else:
            # Use completion model for GPT-3 models and instruct models
            llm = OpenAI(
                api_key=api_key,
                model=model_name,  # Note: use 'model' not 'model_name' for langchain_openai
                max_tokens=max_tokens,
                temperature=temperature
            )
            response = llm.invoke(prompt)
            return {"generated_text": response}
    except ImportError:
        return {"error": "Please install required packages: pip install langchain-openai"}
    except Exception as e:
        return {"error": str(e)}

# Create two columns for input and output
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Input")

    # Text input area
    user_input = st.text_area(
        "Enter your prompt:",
        value="Which one is larger, 9.11 or 9.9?",
        height=150,
        help="Enter the text you want the model to complete"
    )

    # Compact model selection below input
    selected_model = st.selectbox(
        "Model",
        [
            "GPT-1",
            "GPT-2",
            # "GPT-3",  # hidden from the UI; backend mapping kept below
            "ChatGPT (GPT-3.5-turbo)",
            "GPT-4",
            "GPT-4o"
        ],
        index=2,  # Default to ChatGPT (GPT-3.5-turbo)
        help="Choose a GPT model"
    )

    # Advanced parameters in an expander
    with st.expander("Advanced Parameters"):
        max_length = st.slider("Max Length/Tokens", 10, 2000, 500)
        temperature = st.slider("Temperature", 0.1, 2.0, 0.7, 0.1)

        if selected_model in ["GPT-1", "GPT-2"]:
            top_p = st.slider("Top P", 0.1, 1.0, 0.9, 0.1)
        else:
            top_p = 0.9  # Default value for non-HuggingFace models

    # Generate button
    generate_button = st.button("Generate Text", type="primary", use_container_width=True)

with col2:
    st.subheader("Output")

    # Create a placeholder for the output
    output_container = st.container()

    if generate_button:
        if not user_input:
            st.warning("Please enter some text to generate completions")
        else:
            # Determine which API to use based on selected model
            if selected_model in ["GPT-1", "GPT-2"]:
                # Use HuggingFace endpoint
                endpoint_url = GPT1_ENDPOINT if selected_model == "GPT-1" else GPT2_ENDPOINT

                with st.spinner(f"Generating text with {selected_model}..."):
                    # Prepare the payload
                    payload = {
                        "inputs": user_input,
                        "parameters": {
                            "max_length": max_length,
                            "temperature": temperature,
                            "top_p": top_p
                        }
                    }

                    # Make the API call
                    result = query_huggingface(payload, endpoint_url)

                    # Display the result
                    with output_container:
                        if "error" in result:
                            st.error(f"Error: {result['error']}")
                            if "paused" in str(result.get("error", "")).lower():
                                st.info("The endpoint is paused. Please contact the administrator.")
                        else:
                            # Handle different response formats
                            if isinstance(result, list) and len(result) > 0:
                                if "generated_text" in result[0]:
                                    st.success(f"Generated Text ({selected_model}):")
                                    st.write(result[0]["generated_text"])
                                else:
                                    st.json(result)
                            elif isinstance(result, dict):
                                if "generated_text" in result:
                                    st.success(f"Generated Text ({selected_model}):")
                                    st.write(result["generated_text"])
                                else:
                                    st.json(result)
                            else:
                                st.json(result)

                            # Show raw response in expander
                            with st.expander("View Raw Response"):
                                st.json(result)

            else:
                # Use OpenAI API for GPT-3, GPT-3.5, GPT-4, GPT-4o
                # Map display names to OpenAI model names
                model_mapping = {
                    "GPT-3": "davinci-002",
                    "ChatGPT (GPT-3.5-turbo)": "gpt-3.5-turbo",
                    "GPT-4": "gpt-4",
                    "GPT-4o": "gpt-4o"
                }

                openai_model = model_mapping[selected_model]

                with st.spinner(f"Generating text with {selected_model}..."):
                    # Call OpenAI API using pre-configured key
                    result = query_openai(
                        prompt=user_input,
                        api_key=OPENAI_API_KEY,
                        model_name=openai_model,
                        max_tokens=max_length,
                        temperature=temperature
                    )

                    # Display the result
                    with output_container:
                        if "error" in result:
                            st.error(f"Error: {result['error']}")
                        else:
                            st.success(f"Generated Text ({selected_model}):")
                            st.write(result["generated_text"])

                            # Show raw response in expander
                            with st.expander("View Raw Response"):
                                st.json(result)

# Add information in the sidebar
with st.sidebar:
    st.header("About This App")

    st.markdown("""
    This app provides access to multiple GPT models:

    - **GPT-1**: Original GPT model (HuggingFace)
    - **GPT-2**: Improved text generation (HuggingFace)
    - **ChatGPT**: GPT-3.5-turbo (OpenAI)
    - **GPT-4**: Advanced reasoning (OpenAI)
    - **GPT-4o**: Latest optimized model (OpenAI)

    All API keys are pre-configured. Just select a model and start generating text!
    """)

    st.divider()

    # Test connection button
    if st.button("Test Connection"):
        with st.spinner("Testing connection..."):
            if selected_model in ["GPT-1", "GPT-2"]:
                # Test HuggingFace endpoint
                test_endpoint = GPT1_ENDPOINT if selected_model == "GPT-1" else GPT2_ENDPOINT
                test_payload = {
                    "inputs": "Hello",
                    "parameters": {}
                }
                test_result = query_huggingface(test_payload, test_endpoint)
                if "error" in test_result:
                    st.error(f"Connection failed: {test_result['error']}")
                else:
                    st.success(f"{selected_model} connection successful!")
            else:
                # Test OpenAI API
                model_mapping = {
                    "GPT-3": "davinci-002",
                    "ChatGPT (GPT-3.5-turbo)": "gpt-3.5-turbo",
                    "GPT-4": "gpt-4",
                    "GPT-4o": "gpt-4o"
                }
                test_model = model_mapping[selected_model]
                test_result = query_openai(
                    prompt="Hello",
                    api_key=OPENAI_API_KEY,
                    model_name=test_model,
                    max_tokens=10,
                    temperature=0.7
                )
                if "error" in test_result:
                    st.error(f"Connection failed: {test_result['error']}")
                else:
                    st.success(f"{selected_model} connection successful!")

    st.divider()

    st.info(
        """
        **Required Libraries:**
        ```bash
        pip install streamlit requests
        pip install langchain-openai  # For OpenAI models
        ```
        """
    )