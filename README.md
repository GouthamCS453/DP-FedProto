# Federated Learning with Prototype Security Analysis

A comprehensive federated learning simulation framework that implements privacy-preserving machine learning on distributed datasets, with a focus on security analysis and reverse attack testing.

## Overview

This project simulates a federated learning environment where multiple clients train a shared neural network model on their local MNIST data without sharing raw data with a central server. The framework also includes security vulnerability assessments to evaluate whether private training data can be reconstructed through reverse attacks on shared model weights and aggregated prototypes.

## Key Features

- **Federated Learning Simulation**: Multiple clients train locally and share only model updates with the server
- **Prototype-Based Learning**: Aggregates class prototypes across clients for improved model performance
- **Security Analysis**: Tests three types of reverse attacks:
  - **Prototype Inversion**: Direct inversion of prototype vectors back to pixel space
  - **Gradient-Based DLG Attack**: Simulates Deep Leakage from Gradients with prototype alignment loss
  - **Prototype-Guided Attack**: Combines both techniques for strongest data reconstruction attempt
- **MNIST Dataset**: Uses the MNIST handwritten digit dataset for training and evaluation
- **Model Persistence**: Saves and loads trained models and prototypes for reproducibility

## Project Structure

```
project_mini/
├── README.md                              # This file
├── .gitignore                            # Git ignore rules
├── federated_learning_fixed.ipynb        # Main federated learning simulation notebook
├── server_with_prototype.ipynb           # Server-side aggregation logic notebook
├── prototype_reverse_attack.py           # Reverse attack implementations
├── reverse_attack_with_label.py          # Label recovery from gradients
├── federated_learning_simulation.html    # HTML visualization of results
├── federated_learning v2.pptx            # Project presentation
├── global_prototypes.pt                  # Saved global class prototypes
├── output.png                            # Sample output visualization
├── data/
│   └── MNIST/                            # MNIST dataset (auto-downloaded)
│       └── raw/                          # Raw MNIST files
├── fed_output/                           # Federated learning outputs
│   ├── global_model.pt                   # Final aggregated global model
│   ├── global_prototypes.pt              # Final aggregated prototypes
│   └── updates/                          # Per-client model/prototype updates
└── updates/                              # Legacy client update files
```

## Setup

### Prerequisites

- Python 3.7+
- PyTorch
- NumPy, SciPy, Scikit-learn
- Matplotlib
- Jupyter Notebook (for .ipynb files)
- TorchVision

### Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd project_mini
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install torch torchvision numpy matplotlib scikit-learn jupyter
   ```

4. **Download MNIST dataset** (automatic on first run):
   The MNIST dataset will be automatically downloaded to `data/MNIST/` when running the notebooks.

## Usage

### Running the Federated Learning Simulation

1. **Start the Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

2. **Open `federated_learning_fixed.ipynb`**:
   - This notebook simulates the federated learning process
   - Multiple clients train locally on MNIST data
   - Model updates are aggregated at the server
   - Final accuracy and metrics are computed

3. **Open `server_with_prototype.ipynb`**:
   - Implements server-side prototype aggregation
   - Combines client prototypes into global prototypes
   - Manages global model updates

### Running Security Analysis

**Test reverse attacks on model weights**:
```bash
python prototype_reverse_attack.py
```

This script tests three attack scenarios:
- Direct prototype inversion
- Gradient-based DLG with prototype alignment
- Prototype-guided gradient attack (strongest)

**Label recovery from gradients**:
```bash
python reverse_attack_with_label.py
```

This analyzes how much information about training labels can be recovered from gradient updates.

## Key Components

### Models

- **SimpleNN**: Basic neural network with feature extraction and classification layers
- Trained on MNIST for digit classification (10 classes)
- Supports both model weight sharing and prototype aggregation

### Clients

- Multiple independent clients with local MNIST data subsets
- Local training using standard SGD
- Generates model updates and class prototypes
- Communicates only updates to central server

### Server

- Aggregates client model updates using federated averaging
- Aggregates class prototypes across clients
- Maintains global model and prototype state
- Evaluates global model performance

### Security Attacks

- **Prototype Inversion**: Uses gradient-based optimization to find input that produces target prototype
- **Gradient Leakage**: Reconstructs training data from shared gradient updates
- **Combined Attack**: Uses prototype inversion results as initialization for gradient-based attacks

## Outputs

- `fed_output/global_model.pt`: Final trained global model
- `fed_output/global_prototypes.pt`: Aggregated class prototypes
- `fed_output/updates/`: Per-client model and prototype updates
- `federated_learning_simulation.html`: Interactive visualization of results
- `output.png`: Sample reconstructed images from reverse attacks

## Performance Metrics

The project tracks:
- **Accuracy**: Classification accuracy on test set
- **MSE**: Mean Squared Error for reconstructed vs. original data
- **Privacy Leakage**: Quantified by successful reconstruction quality

## Security Implications

This project demonstrates:
1. **Privacy risks** in federated learning when prototype information is shared
2. **Feasibility** of reconstructing private training data from model updates
3. **Need for privacy-preserving techniques** like differential privacy or secure aggregation

**Note**: This is for educational and research purposes. Use findings responsibly when deploying federated learning systems.

## Future Enhancements

- [ ] Implement differential privacy mechanisms
- [ ] Add secure aggregation protocols
- [ ] Extend to non-IID data distributions
- [ ] Support different neural network architectures
- [ ] Implement communication-efficient compression
- [ ] Add Byzantine-robust aggregation methods

## References

- McMahan, B., et al. (2016). "Communication-Efficient Learning of Deep Networks from Decentralized Data"
- Zhu, L., et al. (2019). "Deep Leakage from Gradients"
- Prototype-based federated learning research

## License

[Specify your license here]

## Authors

[Your name/team]

## Contact

For questions or issues, please open an issue in the repository or contact the project maintainers.
