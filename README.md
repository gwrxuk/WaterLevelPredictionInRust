# Water Level Prediction using Linear Regression (Rust)

This project implements a linear regression model in Rust to predict water levels based on environmental factors such as temperature, humidity, atmospheric pressure, and rainfall. It provides a high-performance, memory-safe alternative to the C implementation with modern Rust features.

## Features

- **Multiple Linear Regression**: Uses gradient descent algorithm to train the model
- **Feature Normalization**: Automatically normalizes input features for better convergence
- **Model Persistence**: Save and load trained models using CSV format
- **Interactive Prediction**: Command-line interface for making predictions
- **Performance Metrics**: Calculates R-squared, MSE, RMSE, and MAE
- **Sample Dataset**: Includes realistic water level data for testing
- **ASCII Visualizations**: Built-in terminal-based plots for training progress, predictions, and residuals
- **Advanced Python Plots**: Professional matplotlib-based visualizations with correlation heatmaps and distribution plots
- **CLI Interface**: Modern command-line interface using clap
- **Memory Safety**: Rust's ownership system ensures memory safety without garbage collection
- **Parallel Processing**: Uses rayon for potential parallel computations

## Project Structure

```
├── Cargo.toml           # Rust package configuration
├── src/
│   ├── lib.rs           # Core linear regression implementation
│   ├── main.rs          # CLI application entry point
│   └── visualization.rs # Visualization modules (ASCII and advanced)
├── water_level_data.csv # Sample training dataset
└── README.md           # This file
```

## Data Format

The CSV file should contain the following columns:
- `temperature`: Temperature in Celsius
- `humidity`: Humidity percentage (0-100)
- `pressure`: Atmospheric pressure in hPa
- `rainfall`: Rainfall amount in mm
- `water_level`: Target variable - water level in meters

## Prerequisites

- Rust 1.70+ (install from https://rustup.rs/)
- For advanced visualizations: Python 3.x with matplotlib, seaborn, pandas, scipy

## Building and Running

### Build the project
```bash
cargo build --release
```

### Run with default training
```bash
cargo run --release
```

### CLI Commands

#### Train the model
```bash
cargo run --release -- train --input water_level_data.csv --output trained_model.csv
```

#### Train with advanced plots
```bash
cargo run --release -- train --plots --plot-dir plots/
```

#### Interactive prediction mode
```bash
cargo run --release -- predict --interactive --model trained_model.csv
```

#### Batch prediction
```bash
cargo run --release -- predict --model trained_model.csv --input test_data.csv
```

#### Evaluate model performance
```bash
cargo run --release -- eval --model trained_model.csv --test-data test_data.csv
```

### Command Options

#### Train Command
- `--input, -i`: Input CSV file with training data (default: water_level_data.csv)
- `--output, -o`: Output file for trained model (default: trained_model.csv)
- `--learning-rate, -l`: Learning rate for gradient descent (default: 0.01)
- `--iterations, -n`: Number of iterations (default: 1000)
- `--plots`: Generate advanced plots using plotters
- `--plot-dir`: Output directory for plots (default: plots)

#### Predict Command
- `--model, -m`: Model file to load (default: trained_model.csv)
- `--input, -i`: Input CSV file with prediction data
- `--interactive`: Interactive prediction mode

#### Eval Command
- `--model, -m`: Model file to load (default: trained_model.csv)
- `--test-data, -t`: Test data file (default: water_level_data.csv)

## Usage Examples

### Basic Training
```bash
# Train with default parameters
cargo run --release

# Train with custom parameters
cargo run --release -- train -i data.csv -o model.csv -l 0.005 -n 2000
```

### Interactive Prediction
```bash
cargo run --release -- predict --interactive
# Follow prompts to enter environmental conditions
```

### Batch Processing
```bash
# Predict for multiple samples
cargo run --release -- predict -m trained_model.csv -i test_data.csv

# Evaluate model performance
cargo run --release -- eval -m trained_model.csv -t test_data.csv
```

## Algorithm Details

### Linear Regression Model
The model predicts water level using the equation:
```
water_level = θ₀ + θ₁×temperature + θ₂×humidity + θ₃×pressure + θ₄×rainfall
```

Where:
- θ₀: Intercept term
- θ₁-θ₄: Feature coefficients

### Gradient Descent
The algorithm minimizes the Mean Squared Error cost function using gradient descent:
- Learning rate: 0.01 (adjustable)
- Iterations: 1000 (adjustable)
- Feature normalization for better convergence

### Rust-Specific Features
- **Memory Safety**: No null pointer dereferences or buffer overflows
- **Zero-Cost Abstractions**: High-level abstractions with no runtime overhead
- **Ownership System**: Prevents data races and memory leaks
- **Pattern Matching**: Elegant error handling and data manipulation
- **Trait System**: Generic programming with compile-time guarantees

## Model Performance

The trained model performance is evaluated using:
- **Mean Squared Error (MSE)**: Average squared difference between predicted and actual values
- **Root Mean Squared Error (RMSE)**: Square root of MSE
- **Mean Absolute Error (MAE)**: Average absolute difference
- **R-squared**: Proportion of variance explained by the model (0-1, higher is better)

## Visualization Features

### ASCII Plots (Built-in)
- Training progress visualization
- Predictions vs actual scatter plot
- Residual analysis plots
- Feature correlation matrix

### Advanced Plots (Optional)
- Professional matplotlib-based visualizations
- Correlation heatmaps
- Feature distribution plots
- Residual analysis with Q-Q plots

## Performance Comparison

Compared to the C implementation:
- **Memory Safety**: Rust prevents common memory errors
- **Performance**: Similar performance to C with better safety
- **Maintainability**: More readable and maintainable code
- **Error Handling**: Explicit error handling with Result types
- **Package Management**: Cargo handles dependencies automatically

## Dependencies

### Core Dependencies
- `serde`: Serialization/deserialization for model persistence
- `clap`: Command-line argument parsing
- `plotters`: Advanced plotting and visualization
- `rand`: Random number generation
- `rayon`: Parallel processing capabilities

### Development Dependencies
- `criterion`: Benchmarking framework

## Customization

### Adding More Features
1. Modify the `WaterLevelData` structure in `lib.rs`
2. Update the prediction function to include new features
3. Adjust the gradient descent function for the new parameters

### Tuning Hyperparameters
- Learning rate: Use `--learning-rate` parameter
- Iterations: Use `--iterations` parameter
- Regularization: Add L1/L2 regularization terms to the cost function

### Using Your Own Data
1. Prepare a CSV file with the same format as `water_level_data.csv`
2. Use the `--input` parameter to specify your data file

## Example Output

```
=== Water Level Prediction using Linear Regression (Rust) ===

Loading training data...
Loaded 30 samples from water_level_data.csv

Normalizing features...

Training the model...
Starting gradient descent...
Learning rate: 0.0100, Iterations: 1000
Iteration 100: Cost = 0.123456
...
Iteration 1000: Cost = 0.045678
Gradient descent completed.

Final Model Parameters:
Intercept (theta0): 2.456789
Temperature coefficient (theta1): 0.123456
Humidity coefficient (theta2): 0.234567
Pressure coefficient (theta3): -0.345678
Rainfall coefficient (theta4): 0.456789

Model Performance:
Final Cost (MSE): 0.045678
R-squared: 0.8234 (82.34%)

=== Generating Visualizations ===
[ASCII plots displayed here...]

=== Sample Predictions ===
Sample  Actual  Predicted  Error
------  ------  ---------  -----
1       2.10    2.08       0.020
2       2.80    2.75       0.050
...
```

## License

This project is provided as educational material for learning linear regression implementation in Rust.

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.
