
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
- PyTest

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
├── .gitignore
├── Bank_Assistant_Implementation_and_Evaluation.ipynb
│
└── tests/
    └── A1_test_assistant.py
```

## Setup and Execution

1. Clone the repository

git clone https://github.com/stiwar99/Group_150_A1_PhaseI_Repository.git
cd Group_150_A1_PhaseI_Repository

2. Create and activate a virtual environment (recommended)

- macOS / Linux:

python3 -m venv venv
source venv/bin/activate

- Windows:

python -m venv venv
venv\Scripts\activate

3. Install dependencies

python -m pip install -r requirements.txt

4. Run the Streamlit application

streamlit run app.py

Open the local URL displayed in the terminal to access the application.

## Testing

The project includes automated functional tests implemented using Pytest.

The test file is:

### tests/A1_test_assistant.py

Run the tests from the repository root:

python -m pytest tests/A1_test_assistant.py -v

The automated tests cover:

- Customer profile lookup.
- Card status lookup.
- Card blocking with confirmation.
- Card blocking cancellation without modifying card status.
- Contact detail updates with confirmation.
- Invalid email validation.
- Unknown customer handling.
- Prevention of repeated blocking of an already-blocked card.

The implementation notebook also contains conversational scenarios, experiments, and additional evaluation evidence.

## Scenarios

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

