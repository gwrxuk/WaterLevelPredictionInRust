use water_level_predictor::{LinearRegression, WaterLevelData};
use water_level_predictor::visualization::{AsciiVisualization, FileVisualization};
use clap::{Parser, Subcommand};
use std::io::{self, Write};

#[derive(Parser)]
#[command(name = "water_level_predictor")]
#[command(about = "Water Level Prediction using Linear Regression in Rust")]
#[command(version = "1.0")]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Train the model with visualization
    Train {
        /// Input CSV file with training data
        #[arg(short, long, default_value = "water_level_data.csv")]
        input: String,
        
        /// Output file for trained model
        #[arg(short, long, default_value = "trained_model.csv")]
        output: String,
        
        /// Learning rate for gradient descent
        #[arg(short, long, default_value = "0.01")]
        learning_rate: f64,
        
        /// Number of iterations
        #[arg(short, long, default_value = "1000")]
        iterations: usize,
        
        /// Generate advanced plots
        #[arg(long)]
        plots: bool,
        
        /// Output directory for plots
        #[arg(long, default_value = "plots")]
        plot_dir: String,
    },
    /// Load trained model and make predictions
    Predict {
        /// Model file to load
        #[arg(short, long, default_value = "trained_model.csv")]
        model: String,
        
        /// Input CSV file with prediction data
        #[arg(short, long)]
        input: Option<String>,
        
        /// Interactive prediction mode
        #[arg(long)]
        interactive: bool,
    },
    /// Evaluate model performance
    Eval {
        /// Model file to load
        #[arg(short, long, default_value = "trained_model.csv")]
        model: String,
        
        /// Test data file
        #[arg(short, long, default_value = "water_level_data.csv")]
        test_data: String,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        Some(Commands::Train { input, output, learning_rate, iterations, plots, plot_dir }) => {
            train_model(&input, &output, learning_rate, iterations, plots, &plot_dir)?;
        }
        Some(Commands::Predict { model, input, interactive }) => {
            if interactive {
                interactive_prediction(&model)?;
            } else if let Some(input_file) = input {
                batch_prediction(&model, &input_file)?;
            } else {
                println!("Error: Either --input or --interactive must be specified");
            }
        }
        Some(Commands::Eval { model, test_data }) => {
            evaluate_model(&model, &test_data)?;
        }
        None => {
            // Default: run training with visualization
            train_model("water_level_data.csv", "trained_model.csv", 0.01, 1000, true, "plots")?;
        }
    }

    Ok(())
}

fn train_model(
    input_file: &str,
    output_file: &str,
    learning_rate: f64,
    iterations: usize,
    generate_plots: bool,
    _plot_dir: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Water Level Prediction using Linear Regression (Rust) ===\n");

    // Load training data
    println!("Loading training data...");
    let mut training_data = LinearRegression::load_data_from_file(input_file)?;

    // Initialize model
    let mut model = LinearRegression::new();

    // Normalize features
    println!("\nNormalizing features...");
    model.normalize_features(&mut training_data);

    // Train the model
    println!("\nTraining the model...");
    model.gradient_descent(&training_data, learning_rate, iterations);

    // Display final model parameters
    println!("\nFinal Model Parameters:");
    println!("Intercept (theta0): {:.6}", model.params.theta0);
    println!("Temperature coefficient (theta1): {:.6}", model.params.theta1);
    println!("Humidity coefficient (theta2): {:.6}", model.params.theta2);
    println!("Pressure coefficient (theta3): {:.6}", model.params.theta3);
    println!("Rainfall coefficient (theta4): {:.6}", model.params.theta4);

    // Calculate and display model performance
    let final_cost = model.compute_cost(&training_data);
    let r_squared = model.calculate_r_squared(&training_data);

    println!("\nModel Performance:");
    println!("Final Cost (MSE): {:.6}", final_cost);
    println!("R-squared: {:.4} ({:.2}%)", r_squared, r_squared * 100.0);

    // Save the trained model
    println!("\nSaving trained model...");
    model.save_model(output_file)?;

    // Generate visualizations
    println!("\n=== Generating Visualizations ===");

    // ASCII visualizations
    AsciiVisualization::plot_training_progress(&model.cost_history, 80, 20);
    model.print_correlation_matrix(&training_data);
    AsciiVisualization::plot_predictions_vs_actual(&training_data, &model);
    AsciiVisualization::plot_residuals(&training_data, &model);

    // Save data for plotting
    model.save_plot_data(&training_data, "plot_data.csv")?;

    // Create Python visualization script if requested
    if generate_plots {
        println!("\nCreating Python visualization script...");
        FileVisualization::create_python_visualizer("visualize.py")?;
    }

    // Demonstrate predictions on a few samples
    println!("\n=== Sample Predictions ===");
    println!("Sample\tActual\tPredicted\tError");
    println!("------\t------\t---------\t-----");

    for (i, sample) in training_data.iter().take(5).enumerate() {
        let prediction = model.predict(sample);
        let error = (prediction - sample.water_level).abs();

        println!("{}\t{:.2}\t{:.2}\t\t{:.3}",
                i + 1,
                sample.water_level,
                prediction,
                error);
    }

    Ok(())
}

fn interactive_prediction(model_file: &str) -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Interactive Prediction Mode ===");
    println!("Enter environmental conditions to predict water level:");
    println!("(Enter 'quit' to exit)\n");

    let mut model = LinearRegression::new();
    model.load_model(model_file)?;

    loop {
        print!("Enter temperature (C): ");
        io::stdout().flush()?;
        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let input = input.trim();

        if input == "quit" {
            break;
        }

        let temperature: f64 = match input.parse() {
            Ok(val) => val,
            Err(_) => {
                println!("Invalid input. Please enter a number or 'quit' to exit.");
                continue;
            }
        };

        print!("Enter humidity (%): ");
        io::stdout().flush()?;
        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let humidity: f64 = match input.trim().parse() {
            Ok(val) => val,
            Err(_) => {
                println!("Invalid input. Please enter a number.");
                continue;
            }
        };

        print!("Enter pressure (hPa): ");
        io::stdout().flush()?;
        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let pressure: f64 = match input.trim().parse() {
            Ok(val) => val,
            Err(_) => {
                println!("Invalid input. Please enter a number.");
                continue;
            }
        };

        print!("Enter rainfall (mm): ");
        io::stdout().flush()?;
        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let rainfall: f64 = match input.trim().parse() {
            Ok(val) => val,
            Err(_) => {
                println!("Invalid input. Please enter a number.");
                continue;
            }
        };

        let sample = WaterLevelData {
            temperature,
            humidity,
            pressure,
            rainfall,
            water_level: 0.0, // Not used for prediction
        };

        let prediction = model.predict(&sample);
        println!("\nPredicted water level: {:.2} meters\n", prediction);
    }

    Ok(())
}

fn batch_prediction(model_file: &str, input_file: &str) -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Batch Prediction Mode ===");

    let mut model = LinearRegression::new();
    model.load_model(model_file)?;

    let data = LinearRegression::load_data_from_file(input_file)?;

    println!("Sample\tTemperature\tHumidity\tPressure\tRainfall\tPredicted Water Level");
    println!("------\t-----------\t--------\t--------\t--------\t---------------------");

    for (i, sample) in data.iter().enumerate() {
        let prediction = model.predict(sample);
        println!("{}\t{:.2}\t\t{:.2}\t\t{:.2}\t\t{:.2}\t\t{:.2}",
                i + 1,
                sample.temperature,
                sample.humidity,
                sample.pressure,
                sample.rainfall,
                prediction);
    }

    Ok(())
}

fn evaluate_model(model_file: &str, test_data_file: &str) -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Model Evaluation ===");

    let mut model = LinearRegression::new();
    model.load_model(model_file)?;

    let test_data = LinearRegression::load_data_from_file(test_data_file)?;

    let mse = model.compute_cost(&test_data) * 2.0; // Convert back to MSE
    let rmse = mse.sqrt();
    let r_squared = model.calculate_r_squared(&test_data);

    // Calculate MAE
    let mae: f64 = test_data.iter()
        .map(|sample| (model.predict(sample) - sample.water_level).abs())
        .sum::<f64>() / test_data.len() as f64;

    println!("Test Data Performance:");
    println!("MSE: {:.6}", mse);
    println!("RMSE: {:.6}", rmse);
    println!("MAE: {:.6}", mae);
    println!("R-squared: {:.4} ({:.2}%)", r_squared, r_squared * 100.0);

    // Show sample predictions
    println!("\nSample Predictions:");
    println!("Sample\tActual\tPredicted\tError");
    println!("------\t------\t---------\t-----");

    for (i, sample) in test_data.iter().take(10).enumerate() {
        let prediction = model.predict(sample);
        let error = (prediction - sample.water_level).abs();

        println!("{}\t{:.2}\t{:.2}\t\t{:.3}",
                i + 1,
                sample.water_level,
                prediction,
                error);
    }

    Ok(())
}