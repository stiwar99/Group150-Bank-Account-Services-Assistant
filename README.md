
# Bank Account Services Assistant

## Project Overview

The Bank Account Services Assistant is a task-oriented conversational AI application that helps users perform routine banking-related activities through natural-language conversations.

The application supports account information lookup, card status enquiries, card blocking, and updating registered contact details using a synthetic banking dataset and mock banking services.

## Objectives

- Enable users to interact with banking services using natural language.
- Identify user intents using a locally loaded language model.
- Manage multi-turn conversations and dialogue state.
- Validate user-provided information before processing requests.
- Require explicit confirmation before performing write operations.
- Simulate banking operations without connecting to real banking systems.

## Technology Stack

- Python
- Streamlit
- Hugging Face Transformers
- PyTorch
- Qwen2.5-0.5B-Instruct
- Pandas
- Jupyter Notebook

## Dataset

The project uses the synthetic `NPCI/tau-indian-banking` dataset for customer and banking-related information.

No real customer information or live banking APIs are used.

## Key Features

1. Account profile and information lookup.
2. Card status enquiry.
3. Card blocking with user confirmation.
4. Registered email and phone number updates with validation and confirmation.
5. Multi-turn dialogue management.
6. Mock service responses for banking operations.

## Architecture

The application follows a hybrid architecture:

- **Qwen language model:** Interprets natural-language user requests and predicts intents.
- **Python rule-based logic:** Handles intent normalization, validation, and business rules.
- **Dialogue manager:** Maintains conversation state and manages pending actions.
- **Mock banking services:** Simulate account and card operations.
- **Streamlit interface:** Provides the conversational user interface.

The language model does not directly execute banking operations. Python controls validation, confirmation, and service execution.

## Project Structure

```text
Group_150_A1_PhaseI_Repository/
│
├── app.py
├── requirements.txt
├── README.md
├── Bank_Assistant_Implementation_and_Evaluation.ipynb
│
└── tests/
    └── A1_test_assistant.py
```

## Setup and Execution

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the application.

## Testing

The project includes conversational scenarios and functional tests covering:

- Account information enquiries.
- Card status enquiries.
- Card blocking with confirmation.
- Contact detail updates.
- Invalid contact information.
- Missing information and incomplete requests.
- Negative and edge-case scenarios.

Expected and actual results should be documented in the project report.

## Limitations

- Uses synthetic banking data.
- Banking operations are simulated through mock services.
- Does not connect to real banking APIs or financial accounts.
- Model predictions may require rule-based correction for ambiguous requests.

## Team

Group 150

This project is developed as part of the Conversational AI assignment.

