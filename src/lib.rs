use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};

pub mod visualization;

/// Structure to hold water level data point
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaterLevelData {
    pub temperature: f64,     // Temperature in Celsius
    pub humidity: f64,       // Humidity percentage
    pub pressure: f64,       // Atmospheric pressure in hPa
    pub rainfall: f64,       // Rainfall in mm
    pub water_level: f64,    // Water level in meters (target variable)
}

/// Structure to hold model parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelParams {
    pub theta0: f64,         // Intercept
    pub theta1: f64,         // Temperature coefficient
    pub theta2: f64,         // Humidity coefficient
    pub theta3: f64,         // Pressure coefficient
    pub theta4: f64,         // Rainfall coefficient
}

/// Statistics for feature normalization
#[derive(Debug, Clone)]
pub struct NormalizationStats {
    pub temp_mean: f64,
    pub temp_std: f64,
    pub humidity_mean: f64,
    pub humidity_std: f64,
    pub pressure_mean: f64,
    pub pressure_std: f64,
    pub rainfall_mean: f64,
    pub rainfall_std: f64,
}

/// Linear regression model implementation
pub struct LinearRegression {
    pub params: ModelParams,
    pub normalization_stats: Option<NormalizationStats>,
    pub cost_history: Vec<f64>,
}

impl Default for ModelParams {
    fn default() -> Self {
        Self {
            theta0: 0.0,
            theta1: 0.0,
            theta2: 0.0,
            theta3: 0.0,
            theta4: 0.0,
        }
    }
}

impl LinearRegression {
    /// Create a new linear regression model
    pub fn new() -> Self {
        Self {
            params: ModelParams::default(),
            normalization_stats: None,
            cost_history: Vec::new(),
        }
    }

    /// Predict water level using the linear regression model
    pub fn predict(&self, data: &WaterLevelData) -> f64 {
        self.params.theta0 +
        self.params.theta1 * data.temperature +
        self.params.theta2 * data.humidity +
        self.params.theta3 * data.pressure +
        self.params.theta4 * data.rainfall
    }

    /// Compute the mean squared error cost function
    pub fn compute_cost(&self, data: &[WaterLevelData]) -> f64 {
        if data.is_empty() {
            return 0.0;
        }

        let total_cost: f64 = data.iter()
            .map(|sample| {
                let prediction = self.predict(sample);
                let error = prediction - sample.water_level;
                error * error
            })
            .sum();

        total_cost / (2.0 * data.len() as f64)
    }

    /// Calculate normalization statistics from data
    pub fn calculate_normalization_stats(&self, data: &[WaterLevelData]) -> NormalizationStats {
        let n = data.len() as f64;
        
        // Calculate means
        let temp_mean = data.iter().map(|d| d.temperature).sum::<f64>() / n;
        let humidity_mean = data.iter().map(|d| d.humidity).sum::<f64>() / n;
        let pressure_mean = data.iter().map(|d| d.pressure).sum::<f64>() / n;
        let rainfall_mean = data.iter().map(|d| d.rainfall).sum::<f64>() / n;

        // Calculate standard deviations
        let temp_std = (data.iter().map(|d| (d.temperature - temp_mean).powi(2)).sum::<f64>() / n).sqrt();
        let humidity_std = (data.iter().map(|d| (d.humidity - humidity_mean).powi(2)).sum::<f64>() / n).sqrt();
        let pressure_std = (data.iter().map(|d| (d.pressure - pressure_mean).powi(2)).sum::<f64>() / n).sqrt();
        let rainfall_std = (data.iter().map(|d| (d.rainfall - rainfall_mean).powi(2)).sum::<f64>() / n).sqrt();

        NormalizationStats {
            temp_mean,
            temp_std,
            humidity_mean,
            humidity_std,
            pressure_mean,
            pressure_std,
            rainfall_mean,
            rainfall_std,
        }
    }

    /// Normalize features using z-score normalization
    pub fn normalize_features(&mut self, data: &mut [WaterLevelData]) {
        let stats = self.calculate_normalization_stats(data);
        self.normalization_stats = Some(stats.clone());

        for sample in data.iter_mut() {
            sample.temperature = (sample.temperature - stats.temp_mean) / stats.temp_std;
            sample.humidity = (sample.humidity - stats.humidity_mean) / stats.humidity_std;
            sample.pressure = (sample.pressure - stats.pressure_mean) / stats.pressure_std;
            sample.rainfall = (sample.rainfall - stats.rainfall_mean) / stats.rainfall_std;
        }
    }

    /// Perform gradient descent to optimize model parameters
    pub fn gradient_descent(&mut self, data: &[WaterLevelData], learning_rate: f64, iterations: usize) {
        println!("Starting gradient descent...");
        println!("Learning rate: {:.4}, Iterations: {}", learning_rate, iterations);

        self.cost_history.clear();
        self.cost_history.reserve(iterations);

        for iter in 0..iterations {
            let mut temp_theta0 = 0.0;
            let mut temp_theta1 = 0.0;
            let mut temp_theta2 = 0.0;
            let mut temp_theta3 = 0.0;
            let mut temp_theta4 = 0.0;

            // Compute gradients
            for sample in data.iter() {
                let prediction = self.predict(sample);
                let error = prediction - sample.water_level;

                temp_theta0 += error;
                temp_theta1 += error * sample.temperature;
                temp_theta2 += error * sample.humidity;
                temp_theta3 += error * sample.pressure;
                temp_theta4 += error * sample.rainfall;
            }

            // Update parameters
            let n = data.len() as f64;
            self.params.theta0 -= learning_rate * temp_theta0 / n;
            self.params.theta1 -= learning_rate * temp_theta1 / n;
            self.params.theta2 -= learning_rate * temp_theta2 / n;
            self.params.theta3 -= learning_rate * temp_theta3 / n;
            self.params.theta4 -= learning_rate * temp_theta4 / n;

            // Store cost for visualization
            let cost = self.compute_cost(data);
            self.cost_history.push(cost);

            // Print progress every 100 iterations
            if (iter + 1) % 100 == 0 {
                println!("Iteration {}: Cost = {:.6}", iter + 1, cost);
            }
        }

        println!("Gradient descent completed.");
    }

    /// Calculate R-squared (coefficient of determination)
    pub fn calculate_r_squared(&self, data: &[WaterLevelData]) -> f64 {
        if data.is_empty() {
            return 0.0;
        }

        let mean_actual: f64 = data.iter().map(|d| d.water_level).sum::<f64>() / data.len() as f64;

        let ss_tot: f64 = data.iter()
            .map(|d| (d.water_level - mean_actual).powi(2))
            .sum();

        let ss_res: f64 = data.iter()
            .map(|d| {
                let prediction = self.predict(d);
                (d.water_level - prediction).powi(2)
            })
            .sum();

        if ss_tot == 0.0 {
            0.0
        } else {
            1.0 - (ss_res / ss_tot)
        }
    }

    /// Load data from CSV file
    pub fn load_data_from_file(filename: &str) -> Result<Vec<WaterLevelData>, Box<dyn Error>> {
        let file = File::open(filename)?;
        let reader = BufReader::new(file);
        let mut data = Vec::new();

        for (line_num, line) in reader.lines().enumerate() {
            let line = line?;
            
            // Skip header line
            if line_num == 0 {
                continue;
            }

            let fields: Vec<&str> = line.split(',').collect();
            if fields.len() != 5 {
                return Err(format!("Invalid number of fields in line {}: expected 5, got {}", 
                                 line_num + 1, fields.len()).into());
            }

            let sample = WaterLevelData {
                temperature: fields[0].parse()?,
                humidity: fields[1].parse()?,
                pressure: fields[2].parse()?,
                rainfall: fields[3].parse()?,
                water_level: fields[4].parse()?,
            };

            data.push(sample);
        }

        println!("Loaded {} samples from {}", data.len(), filename);
        Ok(data)
    }

    /// Save trained model to file
    pub fn save_model(&self, filename: &str) -> Result<(), Box<dyn Error>> {
        let mut file = File::create(filename)?;
        writeln!(file, "theta0,theta1,theta2,theta3,theta4")?;
        writeln!(file, "{:.6},{:.6},{:.6},{:.6},{:.6}",
                self.params.theta0, self.params.theta1, self.params.theta2,
                self.params.theta3, self.params.theta4)?;
        println!("Model saved to {}", filename);
        Ok(())
    }

    /// Load trained model from file
    pub fn load_model(&mut self, filename: &str) -> Result<(), Box<dyn Error>> {
        let file = File::open(filename)?;
        let reader = BufReader::new(file);
        let mut lines = reader.lines();

        // Skip header line
        lines.next();

        if let Some(line) = lines.next() {
            let line = line?;
            let fields: Vec<&str> = line.split(',').collect();
            
            if fields.len() != 5 {
                return Err(format!("Invalid model file format: expected 5 parameters, got {}", 
                                 fields.len()).into());
            }

            self.params.theta0 = fields[0].parse()?;
            self.params.theta1 = fields[1].parse()?;
            self.params.theta2 = fields[2].parse()?;
            self.params.theta3 = fields[3].parse()?;
            self.params.theta4 = fields[4].parse()?;

            println!("Model loaded from {}", filename);
        }

        Ok(())
    }

    /// Save data for plotting
    pub fn save_plot_data(&self, data: &[WaterLevelData], filename: &str) -> Result<(), Box<dyn Error>> {
        let mut file = File::create(filename)?;
        writeln!(file, "sample_index,temperature,humidity,pressure,rainfall,actual_water_level,predicted_water_level,residual")?;

        for (i, sample) in data.iter().enumerate() {
            let prediction = self.predict(sample);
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

        println!("Data saved for plotting: {}", filename);
        Ok(())
    }

    /// Print feature correlation matrix
    pub fn print_correlation_matrix(&self, data: &[WaterLevelData]) {
        println!("\n=== Feature Correlation Matrix ===");

        let features = vec![
            ("Temp", data.iter().map(|d| d.temperature).collect::<Vec<f64>>()),
            ("Humidity", data.iter().map(|d| d.humidity).collect::<Vec<f64>>()),
            ("Pressure", data.iter().map(|d| d.pressure).collect::<Vec<f64>>()),
            ("Rainfall", data.iter().map(|d| d.rainfall).collect::<Vec<f64>>()),
            ("Water Level", data.iter().map(|d| d.water_level).collect::<Vec<f64>>()),
        ];

        // Print header
        print!("       ");
        for (name, _) in &features {
            print!("{:>8}", name);
        }
        println!();

        // Print correlation matrix
        for (name_i, values_i) in features.iter() {
            print!("{:>7} ", name_i);
            for (_, values_j) in features.iter() {
                let correlation = self.calculate_correlation(values_i, values_j);
                print!("{:>8.3}", correlation);
            }
            println!();
        }
        println!();
    }

    /// Calculate correlation coefficient between two variables
    fn calculate_correlation(&self, x: &[f64], y: &[f64]) -> f64 {
        if x.len() != y.len() || x.is_empty() {
            return 0.0;
        }

        let n = x.len() as f64;
        let mean_x: f64 = x.iter().sum::<f64>() / n;
        let mean_y: f64 = y.iter().sum::<f64>() / n;

        let numerator: f64 = x.iter().zip(y.iter())
            .map(|(xi, yi)| (xi - mean_x) * (yi - mean_y))
            .sum();

        let sum_x2: f64 = x.iter().map(|xi| (xi - mean_x).powi(2)).sum();
        let sum_y2: f64 = y.iter().map(|yi| (yi - mean_y).powi(2)).sum();

        let denominator = (sum_x2 * sum_y2).sqrt();

        if denominator == 0.0 {
            0.0
        } else {
            numerator / denominator
        }
    }
}
