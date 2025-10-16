use crate::{LinearRegression, WaterLevelData};
use std::error::Error;

/// ASCII-based visualization functions for terminal output
pub struct AsciiVisualization;

impl AsciiVisualization {
    /// Plot training progress using ASCII characters
    pub fn plot_training_progress(cost_history: &[f64], plot_width: usize, plot_height: usize) {
        if cost_history.is_empty() {
            return;
        }

        println!("\n=== Training Progress Visualization ===");

        // Find min and max costs for scaling
        let min_cost = cost_history.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let max_cost = cost_history.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        // Add small margin
        let range = max_cost - min_cost;
        let margin = if range == 0.0 { 1.0 } else { range * 0.1 };
        let min_cost = min_cost - margin;
        let max_cost = max_cost + margin;

        println!("Cost Range: {:.6} to {:.6}", min_cost, max_cost);
        println!("Y-axis: Cost, X-axis: Iterations\n");

        // Create plot grid
        let mut plot = vec![vec![' '; plot_width]; plot_height];

        // Add axes
        for col in 0..plot_width {
            plot[plot_height - 1][col] = '-'; // X-axis
        }
        for row in 0..plot_height {
            plot[row][0] = '|'; // Y-axis
        }
        plot[plot_height - 1][0] = '+'; // Origin

        // Plot the cost curve
        for (i, &cost) in cost_history.iter().enumerate() {
            let x = (i * plot_width) / cost_history.len();
            let y = plot_height - 1 - 
                   ((cost - min_cost) * (plot_height - 2) as f64 / (max_cost - min_cost)) as usize;

            if x < plot_width && y < plot_height {
                plot[y][x] = '*';
            }
        }

        // Print the plot
        for (row, line) in plot.iter().enumerate() {
            let y_value = max_cost - (row as f64 * (max_cost - min_cost) / (plot_height - 1) as f64);
            print!("{:.3} |", y_value);
            for &ch in line {
                print!("{}", ch);
            }
            println!();
        }

        // Print X-axis labels
        print!("     +");
        for _ in 0..plot_width {
            print!("-");
        }
        println!();
        print!("     0");
        for i in 1..=5 {
            let pos = (i * plot_width) / 5;
            let value = (i * cost_history.len()) / 5;
            print!("{:>width$}", value, width = pos.saturating_sub(if i > 1 { 2 } else { 1 }));
        }
        println!("\n");
    }

    /// Plot predictions vs actual values
    pub fn plot_predictions_vs_actual(data: &[WaterLevelData], model: &LinearRegression) {
        if data.is_empty() {
            return;
        }

        println!("\n=== Predictions vs Actual Values ===");

        // Find min and max values for scaling
        let mut min_val = data[0].water_level;
        let mut max_val = data[0].water_level;

        for sample in data {
            let prediction = model.predict(sample);
            min_val = min_val.min(prediction).min(sample.water_level);
            max_val = max_val.max(prediction).max(sample.water_level);
        }

        let range = max_val - min_val;
        let margin = if range == 0.0 { 1.0 } else { range * 0.1 };
        min_val -= margin;
        max_val += margin;

        const PLOT_SIZE: usize = 50;
        let mut plot = vec![vec![' '; PLOT_SIZE]; PLOT_SIZE];

        // Add axes and perfect prediction line
        for i in 0..PLOT_SIZE {
            plot[i][i] = '.'; // Perfect prediction line
            plot[i][0] = '|';
            plot[PLOT_SIZE - 1][i] = '-';
        }
        plot[PLOT_SIZE - 1][0] = '+';

        // Plot actual vs predicted points
        for sample in data {
            let actual = sample.water_level;
            let prediction = model.predict(sample);

            let x = ((actual - min_val) * (PLOT_SIZE - 1) as f64 / (max_val - min_val)) as usize;
            let y = PLOT_SIZE - 1 - 
                   ((prediction - min_val) * (PLOT_SIZE - 1) as f64 / (max_val - min_val)) as usize;

            if x < PLOT_SIZE && y < PLOT_SIZE {
                plot[y][x] = '*';
            }
        }

        // Print plot
        println!("Scale: {:.2} to {:.2}", min_val, max_val);
        println!("Y-axis: Predicted, X-axis: Actual");
        println!("'.' = Perfect prediction line, '*' = Data points\n");

        for (row, line) in plot.iter().enumerate() {
            let y_value = max_val - (row as f64 * (max_val - min_val) / (PLOT_SIZE - 1) as f64);
            print!("{:.2} |", y_value);
            for &ch in line {
                print!("{}", ch);
            }
            println!();
        }

        print!("     +");
        for _ in 0..PLOT_SIZE {
            print!("-");
        }
        println!();
        print!("     0");
        for i in 1..=5 {
            let pos = (i * PLOT_SIZE) / 5;
            let value = min_val + (i as f64 * (max_val - min_val) / 5.0);
            print!("{:>width$.1}", value, width = pos.saturating_sub(if i > 1 { 3 } else { 1 }));
        }
        println!("\n");
    }

    /// Plot residuals (errors)
    pub fn plot_residuals(data: &[WaterLevelData], model: &LinearRegression) {
        if data.is_empty() {
            return;
        }

        println!("\n=== Residual Analysis ===");

        // Calculate residuals
        let residuals: Vec<f64> = data.iter()
            .map(|sample| sample.water_level - model.predict(sample))
            .collect();

        let min_residual = residuals.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let max_residual = residuals.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        let range = max_residual - min_residual;
        let margin = if range == 0.0 { 1.0 } else { range * 0.1 };
        let min_residual = min_residual - margin;
        let max_residual = max_residual + margin;

        const PLOT_WIDTH: usize = 60;
        const PLOT_HEIGHT: usize = 20;
        let mut plot = vec![vec![' '; PLOT_WIDTH]; PLOT_HEIGHT];

        // Add zero line and axes
        let zero_line = PLOT_HEIGHT - 1 - 
                       ((0.0 - min_residual) * (PLOT_HEIGHT - 2) as f64 / (max_residual - min_residual)) as usize;
        
        for col in 0..PLOT_WIDTH {
            if zero_line < PLOT_HEIGHT {
                plot[zero_line][col] = '-';
            }
            plot[PLOT_HEIGHT - 1][col] = '-'; // X-axis
        }
        for row in 0..PLOT_HEIGHT {
            plot[row][0] = '|';
        }
        plot[PLOT_HEIGHT - 1][0] = '+';

        // Plot residuals
        for (i, &residual) in residuals.iter().enumerate() {
            let x = (i * PLOT_WIDTH) / data.len();
            let y = PLOT_HEIGHT - 1 - 
                   ((residual - min_residual) * (PLOT_HEIGHT - 2) as f64 / (max_residual - min_residual)) as usize;

            if x < PLOT_WIDTH && y < PLOT_HEIGHT {
                plot[y][x] = '*';
            }
        }

        // Print plot
        println!("Residual Range: {:.4} to {:.4}", min_residual, max_residual);
        println!("Y-axis: Residuals, X-axis: Sample Index");
        println!("'-' = Zero line, '*' = Residuals\n");

        for (row, line) in plot.iter().enumerate() {
            let y_value = max_residual - (row as f64 * (max_residual - min_residual) / (PLOT_HEIGHT - 1) as f64);
            print!("{:.4} |", y_value);
            for &ch in line {
                print!("{}", ch);
            }
            println!();
        }

        print!("     +");
        for _ in 0..PLOT_WIDTH {
            print!("-");
        }
        println!();
        print!("     0");
        for i in 1..=5 {
            let pos = (i * PLOT_WIDTH) / 5;
            let value = (i * data.len()) / 5;
            print!("{:>width$}", value, width = pos.saturating_sub(if i > 1 { 2 } else { 1 }));
        }
        println!("\n");
    }
}

/// Simple file-based visualization for Python processing
pub struct FileVisualization;

impl FileVisualization {
    /// Save data for Python plotting (similar to C version)
    pub fn save_for_python_plotting(
        data: &[WaterLevelData], 
        model: &LinearRegression,
        filename: &str
    ) -> Result<(), Box<dyn Error>> {
        use std::fs::File;
        use std::io::Write;

        let mut file = File::create(filename)?;
        writeln!(file, "sample_index,temperature,humidity,pressure,rainfall,actual_water_level,predicted_water_level,residual")?;

        for (i, sample) in data.iter().enumerate() {
            let prediction = model.predict(sample);
            let residual = sample.water_level - prediction;

            writeln!(file, "{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
                    i + 1,
                    sample.temperature,
                    sample.humidity,
                    sample.pressure,
                    sample.rainfall,
                    sample.water_level,
                    prediction,
                    residual)?;
        }

        println!("Data saved for Python plotting: {}", filename);
        Ok(())
    }

    /// Create a simple Python script for visualization
    pub fn create_python_visualizer(filename: &str) -> Result<(), Box<dyn Error>> {
        use std::fs::File;
        use std::io::Write;

        let python_code = r#"#!/usr/bin/env python3
"""
Simple visualization script for water level prediction data
Run this script after generating plot_data.csv from the Rust program
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def main():
    try:
        # Load data
        data = pd.read_csv('plot_data.csv')
        print(f"Loaded {len(data)} samples")
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Predictions vs Actual
        axes[0, 0].scatter(data['actual_water_level'], data['predicted_water_level'], alpha=0.7)
        min_val = min(data['actual_water_level'].min(), data['predicted_water_level'].min())
        max_val = max(data['actual_water_level'].max(), data['predicted_water_level'].max())
        axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect prediction')
        axes[0, 0].set_xlabel('Actual Water Level')
        axes[0, 0].set_ylabel('Predicted Water Level')
        axes[0, 0].set_title('Predictions vs Actual')
        axes[0, 0].legend()
        
        # 2. Residuals
        axes[0, 1].scatter(data['sample_index'], data['residual'], alpha=0.7)
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('Sample Index')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residual Analysis')
        
        # 3. Feature vs Target
        axes[1, 0].scatter(data['rainfall'], data['actual_water_level'], alpha=0.7)
        axes[1, 0].set_xlabel('Rainfall')
        axes[1, 0].set_ylabel('Water Level')
        axes[1, 0].set_title('Rainfall vs Water Level')
        
        # 4. Temperature vs Target
        axes[1, 1].scatter(data['temperature'], data['actual_water_level'], alpha=0.7)
        axes[1, 1].set_xlabel('Temperature')
        axes[1, 1].set_ylabel('Water Level')
        axes[1, 1].set_title('Temperature vs Water Level')
        
        plt.tight_layout()
        plt.savefig('rust_visualizations.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print statistics
        r_squared = data['predicted_water_level'].corr(data['actual_water_level']) ** 2
        mse = np.mean((data['actual_water_level'] - data['predicted_water_level']) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(data['actual_water_level'] - data['predicted_water_level']))
        
        print(f"\nModel Performance:")
        print(f"R-squared: {r_squared:.4f}")
        print(f"MSE: {mse:.6f}")
        print(f"RMSE: {rmse:.6f}")
        print(f"MAE: {mae:.6f}")
        
    except FileNotFoundError:
        print("Error: plot_data.csv not found. Please run the Rust program first.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
"#;

        let mut file = File::create(filename)?;
        file.write_all(python_code.as_bytes())?;
        println!("Python visualization script created: {}", filename);
        Ok(())
    }
}
