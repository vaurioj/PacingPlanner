# Pacing Planner

A Streamlit application for planning private market investment pacing strategies.

## Project Structure

```
PacingPlanner/
├── app/
│   ├── main.py              # Main Streamlit application
│   └── requirements.txt     # Python dependencies
└── src/
    └── pacing/
        ├── __init__.py      # Package initialization
        └── models.py        # Pydantic data models
```

## Features

- **Portfolio Configuration**: Set current plan assets, PM NAV, and target allocation
- **Strategy Management**: Configure up to 3 investment strategies with target weights
- **Assumptions**: Set return assumptions and holding periods
- **Validation**: Built-in validation using Pydantic models
- **Visualization**: Interactive charts showing strategy allocation and curves

## Installation

1. Navigate to the project directory:
   ```bash
   cd PacingPlanner
   ```

2. Install dependencies:
   ```bash
   pip install -r app/requirements.txt
   ```

## Running the Application

1. Start the Streamlit app:
   ```bash
   streamlit run app/main.py
   ```

2. Open your browser and navigate to the URL shown in the terminal (typically `http://localhost:8501`)

## Usage

1. **Configure Portfolio**: Use the sidebar to set your current plan assets, PM NAV, and target allocation
2. **Set Strategies**: Configure up to 3 investment strategies with their target weights
3. **Adjust Assumptions**: Modify return assumptions and holding periods as needed
4. **View Results**: The application will validate your inputs and display summaries and visualizations

## Data Models

The application uses Pydantic models for data validation:

- `Strategy`: Individual investment strategy with name and target weight
- `PacingAssumptions`: Return assumptions and curve parameters
- `Constraints`: Investment constraints and limits
- `OfferingSchedule`: Fund offering schedule configuration
- `PortfolioInputs`: Complete portfolio configuration

## Dependencies

- **Streamlit**: Web application framework
- **Pandas**: Data manipulation
- **Plotly**: Interactive visualizations
- **Pydantic**: Data validation
- **NumPy**: Numerical computing
- **OpenPyXL**: Excel file support

## Development

The project follows a modular structure:
- `src/pacing/`: Core business logic and data models
- `app/`: Application layer with Streamlit interface

This separation allows for easy testing and potential reuse of the core models in other applications.
