# CRIP Supplementary Experiments Plan

## Experiment Execution Guide

### Phase 1: Statistical Validation (Week 1)
- Re-run all benchmark experiments with 3 random seeds
- Collect results with mean ± std and 95% CI
- Perform paired t-tests and report p-values

### Phase 2: CKA Verification (Week 2)
- Implement CKA-semantic alignment correlation study
- Semantic component extraction using CAM
- Residual noise quantification via MI

### Phase 3: Theoretical Justification (Week 2-3)
- Empirical verification of Eq. (17) decomposition
- Reconstruction error measurement across datasets
- Robustness to assumption violations

### Phase 4: Efficiency Quantification (Week 3)
- Measure inference latency, memory, FLOPs
- Profile per-component overhead
- Analyze practical trade-offs

### Phase 5: Privacy Attacks (Week 4)
- Model inversion attack implementation
- Membership inference attack
- Gradient-based reconstruction
- Quantify privacy-utility trade-off

### Phase 6: Hyperparameter Sensitivity (Week 4)
- Alpha sensitivity study on all domains
- Calibration batch size analysis
- CKA threshold robustness testing

---

## Code Framework for Experiments

### 1. Statistical Validation Module

```python
# experiments/statistical_validation.py
import numpy as np
from scipy import stats
import json

class StatisticalValidator:
    def __init__(self, num_seeds=3):
        self.num_seeds = num_seeds
        self.results = {}
    
    def run_multiple_seeds(self, method, dataset, seeds):
        """Run experiment with multiple random seeds"""
        accuracies = []
        for seed in seeds:
            acc = self._run_experiment(method, dataset, seed)
            accuracies.append(acc)
        return np.array(accuracies)
    
    def compute_statistics(self, accuracies):
        """Compute mean, std, CI, effect size"""
        mean = np.mean(accuracies)
        std = np.std(accuracies)
        ci_lower = mean - 1.96 * std / np.sqrt(len(accuracies))
        ci_upper = mean + 1.96 * std / np.sqrt(len(accuracies))
        
        return {
            'mean': float(mean),
            'std': float(std),
            'ci_lower': float(ci_lower),
            'ci_upper': float(ci_upper),
            'raw': [float(x) for x in accuracies]
        }
    
    def pairwise_ttest(self, acc1, acc2):
        """Paired t-test between two methods"""
        t_stat, p_value = stats.ttest_rel(acc1, acc2)
        cohens_d = np.mean(acc1 - acc2) / np.std(acc1 - acc2)
        
        return {
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'cohens_d': float(cohens_d),
            'significant': p_value < 0.05
        }
    
    def bonferroni_correction(self, p_values, alpha=0.05):
        """Apply Bonferroni correction for multiple comparisons"""
        adjusted_alpha = alpha / len(p_values)
        return adjusted_alpha

# Usage:
validator = StatisticalValidator(num_seeds=3)
seeds = [42, 123, 456]
crip_accs = validator.run_multiple_seeds('CRIP', 'DomainNet', seeds)
stats_crip = validator.compute_statistics(crip_accs)
print(f"CRIP: {stats_crip['mean']:.2f}% ± {stats_crip['std']:.2f}%")
```

### 2. CKA Verification Module

```python
# experiments/cka_verification.py
import torch
import torch.nn as nn
from sklearn.metrics import pearsonr
import matplotlib.pyplot as plt

class CKAVerification:
    def __init__(self, model):
        self.model = model
        self.activations = {}
    
    def compute_cka(self, features1, features2):
        """Compute Centered Kernel Alignment"""
        # Gram matrices
        K1 = torch.mm(features1, features1.T)
        K2 = torch.mm(features2, features2.T)
        
        # Centering
        n = K1.shape[0]
        H = torch.eye(n) - 1/n * torch.ones(n, n)
        
        K1_centered = torch.mm(torch.mm(H, K1), H)
        K2_centered = torch.mm(torch.mm(H, K2), H)
        
        # CKA
        numerator = torch.sum(K1_centered * K2_centered)
        denominator = torch.sqrt(
            torch.sum(K1_centered * K1_centered) * 
            torch.sum(K2_centered * K2_centered)
        )
        
        return (numerator / denominator).item()
    
    def cka_semantic_alignment_study(self, source_features, target_features, labels):
        """Measure correlation between CKA and semantic alignment"""
        cka_scores = []
        accuracy_gains = []
        
        for i in range(len(source_features)):
            src = source_features[i]
            tgt = target_features[i]
            
            cka = self.compute_cka(src, tgt)
            
            # Train classifier on combined features
            combined = torch.cat([src, tgt], dim=0)
            acc_combined = self._train_and_evaluate(combined, labels)
            
            # Solo performance
            acc_target_only = self._train_and_evaluate(tgt, labels)
            
            gain = acc_combined - acc_target_only
            
            cka_scores.append(cka)
            accuracy_gains.append(gain)
        
        correlation, p_value = pearsonr(cka_scores, accuracy_gains)
        
        return {
            'correlation': correlation,
            'p_value': p_value,
            'cka_scores': cka_scores,
            'accuracy_gains': accuracy_gains
        }
    
    def visualize_cka_alignment(self, cka_scores, accuracy_gains):
        """Scatter plot of CKA vs accuracy gains"""
        plt.figure(figsize=(8, 6))
        plt.scatter(cka_scores, accuracy_gains, alpha=0.6)
        plt.xlabel('CKA Score')
        plt.ylabel('Accuracy Gain (%)')
        plt.title('CKA-Semantic Alignment Correlation')
        plt.grid(True)
        plt.savefig('cka_alignment_correlation.png')
        plt.close()
```

### 3. Decomposition Verification Module

```python
# experiments/decomposition_verification.py
import torch
import torch.nn.functional as F

class DecompositionVerifier:
    def __init__(self, model):
        self.model = model
    
    def measure_decomposition_error(self, features, semantic_comp, residual_comp):
        """Measure reconstruction error: ||f - (S + R)||"""
        reconstructed = semantic_comp + residual_comp
        mse = torch.mean((features - reconstructed) ** 2)
        relative_error = mse / torch.mean(features ** 2)
        
        return {
            'mse': mse.item(),
            'relative_error': relative_error.item(),
            'relative_error_pct': (relative_error.item() * 100)
        }
    
    def semantic_component_verification(self, images, labels, semantic_extractor):
        """Verify semantic components preserve label information"""
        semantic_features = semantic_extractor(images)
        
        # Train simple classifier on semantic features
        acc_semantic = self._train_classifier(semantic_features, labels)
        
        # Train classifier on original features (upper bound)
        original_features = self.model(images)
        acc_original = self._train_classifier(original_features, labels)
        
        preservation_ratio = acc_semantic / acc_original
        
        return {
            'semantic_accuracy': acc_semantic,
            'original_accuracy': acc_original,
            'preservation_ratio': preservation_ratio
        }
    
    def residual_mutual_information(self, residuals, labels):
        """Quantify domain-specific information in residuals"""
        # Estimate mutual information using binning method
        from sklearn.metrics import mutual_info_score
        
        # Discretize continuous features
        residuals_discrete = torch.argmax(residuals, dim=1).numpy()
        
        mi = mutual_info_score(labels, residuals_discrete)
        entropy_labels = self._entropy(labels)
        
        normalized_mi = mi / entropy_labels if entropy_labels > 0 else 0
        
        return {
            'mutual_information': mi,
            'normalized_mi': normalized_mi,
            'label_information_pct': (normalized_mi * 100)
        }
    
    def robustness_to_assumption_violation(self, features, noise_levels=[0.01, 0.05, 0.1]):
        """Test robustness when Eq. (17) is violated"""
        results = []
        
        for noise_level in noise_levels:
            # Add Gaussian noise to violate assumption
            noisy_features = features + noise_level * torch.randn_like(features)
            
            # Measure performance degradation
            acc_clean = self._evaluate_with_noisy_features(features)
            acc_noisy = self._evaluate_with_noisy_features(noisy_features)
            
            degradation = acc_clean - acc_noisy
            degradation_pct = (degradation / acc_clean) * 100
            
            results.append({
                'noise_level': noise_level,
                'accuracy_clean': acc_clean,
                'accuracy_noisy': acc_noisy,
                'degradation': degradation,
                'degradation_pct': degradation_pct
            })
        
        return results
```

### 4. Efficiency Measurement Module

```python
# experiments/efficiency_measurement.py
import time
import torch
import psutil
import os

class EfficiencyMeasurer:
    def __init__(self, model, num_clients=5):
        self.model = model
        self.num_clients = num_clients
        self.measurements = {}
    
    def measure_latency(self, input_tensor, num_runs=100):
        """Measure inference latency"""
        # Warmup
        for _ in range(10):
            _ = self.model(input_tensor)
        
        torch.cuda.synchronize()
        start = time.time()
        
        for _ in range(num_runs):
            _ = self.model(input_tensor)
        
        torch.cuda.synchronize()
        end = time.time()
        
        avg_latency = (end - start) / num_runs * 1000  # ms
        
        return {
            'latency_ms': avg_latency,
            'latency_std': self._estimate_latency_std(input_tensor, 20)
        }
    
    def measure_memory(self, input_tensor):
        """Measure peak GPU memory"""
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        _ = self.model(input_tensor)
        
        torch.cuda.synchronize()
        peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
        
        return {'peak_memory_mb': peak_memory}
    
    def compute_flops(self, input_shape):
        """Estimate FLOPs for forward pass"""
        from ptflops import get_model_complexity_info
        
        flops, params = get_model_complexity_info(
            self.model, 
            input_shape,
            as_strings=False
        )
        
        return {
            'flops': flops,
            'params': params,
            'flops_billions': flops / 1e9,
            'params_millions': params / 1e6
        }
    
    def crip_inference_breakdown(self, input_tensor, num_clients=5):
        """Break down CRIP inference cost"""
        breakdown = {}
        
        # Per-client feature extraction
        client_extraction_time = 0
        for i in range(num_clients):
            start = time.time()
            _ = self.model.forward_client_i(input_tensor, i)
            client_extraction_time += (time.time() - start)
        
        breakdown['client_extraction_total'] = client_extraction_time * 1000  # ms
        breakdown['client_extraction_per_client'] = (client_extraction_time / num_clients) * 1000
        
        # CKA computation
        start = time.time()
        _ = self._compute_cka_batched(num_clients)
        breakdown['cka_computation'] = (time.time() - start) * 1000
        
        # Residual injection
        start = time.time()
        _ = self._residual_injection(num_clients)
        breakdown['residual_injection'] = (time.time() - start) * 1000
        
        breakdown['total'] = sum([v for k, v in breakdown.items() if 'total' not in k])
        
        return breakdown
    
    def generate_efficiency_report(self):
        """Generate comprehensive efficiency report"""
        report = {
            'inference_latency': self.measure_latency(torch.randn(1, 3, 224, 224).cuda()),
            'memory_usage': self.measure_memory(torch.randn(1, 3, 224, 224).cuda()),
            'flops': self.compute_flops((1, 3, 224, 224)),
            'crip_breakdown': self.crip_inference_breakdown(torch.randn(1, 3, 224, 224).cuda())
        }
        return report
```

### 5. Hyperparameter Sensitivity Module

```python
# experiments/hyperparameter_sensitivity.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class HyperparameterSensitivity:
    def __init__(self, model, dataset):
        self.model = model
        self.dataset = dataset
    
    def alpha_sensitivity_study(self, alpha_values=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]):
        """Study sensitivity to residual injection strength alpha"""
        results = {}
        
        for domain in self.dataset.domains:
            domain_results = {}
            for alpha in alpha_values:
                acc = self._evaluate_with_alpha(domain, alpha)
                domain_results[alpha] = acc
            results[domain] = domain_results
        
        # Visualize
        self._plot_alpha_sensitivity(results)
        
        return results
    
    def batch_size_sensitivity(self, batch_sizes=[8, 16, 32, 64, 128]):
        """Study sensitivity to calibration batch size"""
        results = {}
        
        for bs in batch_sizes:
            acc = self._evaluate_with_batch_size(bs)
            cka_reliability = self._measure_cka_reliability(bs)
            memory = self._measure_memory_usage(bs)
            
            results[bs] = {
                'accuracy': acc,
                'cka_reliability': cka_reliability,
                'memory_mb': memory
            }
        
        # Create results table
        df = pd.DataFrame(results).T
        print(df)
        df.to_csv('batch_size_sensitivity.csv')
        
        return results
    
    def cka_threshold_sensitivity(self, thresholds=[0.3, 0.4, 0.5, 0.6, 0.7]):
        """Study sensitivity to CKA selection threshold"""
        results = {}
        
        for tau in thresholds:
            acc = self._evaluate_with_threshold(tau)
            num_channels = self._count_selected_channels(tau)
            robustness = self._measure_selection_robustness(tau)
            
            results[tau] = {
                'accuracy': acc,
                'selected_channels': num_channels,
                'robustness': robustness
            }
        
        return results
    
    def _plot_alpha_sensitivity(self, results):
        """Plot alpha sensitivity curves for all domains"""
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        for domain, accs in results.items():
            alphas = list(accs.keys())
            accuracies = list(accs.values())
            ax.plot(alphas, accuracies, marker='o', label=domain)
        
        ax.set_xlabel('Alpha (Residual Injection Strength)')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Alpha Sensitivity Across Domains')
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        plt.savefig('alpha_sensitivity.png', dpi=300)
        plt.close()
```

### 6. Privacy Attack Module

```python
# experiments/privacy_attacks.py
import torch
import torch.nn as nn
import numpy as np

class PrivacyAttackEvaluator:
    def __init__(self, model):
        self.model = model
    
    def model_inversion_attack(self, shared_features, num_iterations=1000):
        """Attempt to reconstruct inputs from shared features"""
        # Initialize synthetic input
        synthetic_input = torch.randn(
            1, 3, 224, 224, 
            requires_grad=True, 
            device=shared_features.device
        )
        
        optimizer = torch.optim.Adam([synthetic_input], lr=0.1)
        
        best_lpips = float('inf')
        best_synthetic = None
        
        for i in range(num_iterations):
            optimizer.zero_grad()
            
            # Extract features from synthetic input
            extracted_features = self.model.feature_extractor(synthetic_input)
            
            # Reconstruction loss (MSE)
            loss = torch.nn.functional.mse_loss(extracted_features, shared_features)
            
            # Add regularization for naturalness
            tv_loss = self._total_variation_loss(synthetic_input)
            total_loss = loss + 0.1 * tv_loss
            
            total_loss.backward()
            optimizer.step()
            
            # Track best result
            if i % 100 == 0:
                lpips_score = self._compute_lpips(synthetic_input, shared_features)
                if lpips_score < best_lpips:
                    best_lpips = lpips_score
                    best_synthetic = synthetic_input.clone().detach()
        
        return {
            'best_lpips': best_lpips,
            'reconstructed_input': best_synthetic
        }
    
    def membership_inference_attack(self, features, labels, model_shadow=None):
        """Infer membership in training set from features"""
        # Train shadow model on subset
        shadow_accuracies = self._train_shadow_models(features, labels)
        
        # Compute threshold
        threshold = np.median(shadow_accuracies)
        
        # Test on target model
        target_accuracies = self._evaluate_on_target(features)
        
        # Count how many exceed threshold
        member_predictions = target_accuracies > threshold
        
        # Compute attack accuracy against ground truth
        attack_acc = np.mean(member_predictions == labels)
        
        return {
            'attack_accuracy': attack_acc,
            'threshold': threshold,
            'predictions': member_predictions
        }
    
    def gradient_based_reconstruction(self, loss_grads, num_iterations=500):
        """Reconstruct features from gradients"""
        # Initialize dummy features
        dummy_features = torch.randn_like(loss_grads, requires_grad=True)
        
        optimizer = torch.optim.LBFGS([dummy_features], line_search_fn='strong_wolfe')
        
        def closure():
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(dummy_features, loss_grads)
            loss.backward()
            return loss
        
        for _ in range(num_iterations):
            optimizer.step(closure)
        
        # Measure reconstruction quality
        reconstruction_mse = torch.nn.functional.mse_loss(dummy_features, loss_grads)
        
        return {
            'reconstruction_mse': reconstruction_mse.item(),
            'reconstructed_features': dummy_features.detach()
        }
    
    def compute_privacy_metrics(self, shared_features, private_features):
        """Compute quantitative privacy metrics"""
        # Mutual Information
        mi_shared_private = self._estimate_mutual_information(shared_features, private_features)
        entropy_private = self._compute_entropy(private_features)
        
        normalized_mi = mi_shared_private / entropy_private if entropy_private > 0 else 0
        
        return {
            'mutual_information': mi_shared_private,
            'entropy_private': entropy_private,
            'normalized_mutual_information': normalized_mi,
            'privacy_leakage_percentage': normalized_mi * 100
        }
```

---

## Experiment Configuration File

```yaml
# experiments/config.yaml
experiments:
  statistical_validation:
    num_seeds: 3
    seeds: [42, 123, 456]
    datasets: ['DomainNet', 'PACS', 'Office-Home']
    
  cka_verification:
    num_pairs: 100
    visualize: true
    
  decomposition:
    measure_reconstruction_error: true
    measure_mutual_information: true
    noise_levels: [0.01, 0.05, 0.1]
    
  efficiency:
    num_clients: [3, 5, 7]
    input_shape: [1, 3, 224, 224]
    profile_components: true
    
  hyperparameter_sensitivity:
    alpha_values: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    batch_sizes: [8, 16, 32, 64, 128]
    cka_thresholds: [0.3, 0.4, 0.5, 0.6, 0.7]
    
  privacy_attacks:
    model_inversion_iterations: 1000
    membership_inference_shadow_models: 5
    gradient_attack_iterations: 500
```

---

## Results Documentation Template

```python
# experiments/results_tracker.py
import json
from datetime import datetime

class ResultsTracker:
    def __init__(self, experiment_name):
        self.experiment_name = experiment_name
        self.results = {
            'experiment': experiment_name,
            'timestamp': datetime.now().isoformat(),
            'results': {}
        }
    
    def log_result(self, category, metric_name, value):
        """Log a single result"""
        if category not in self.results['results']:
            self.results['results'][category] = {}
        
        self.results['results'][category][metric_name] = value
    
    def save(self, filename=None):
        """Save results to JSON"""
        if filename is None:
            filename = f"results_{self.experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"Results saved to {filename}")

# Usage:
tracker = ResultsTracker('statistical_validation')
tracker.log_result('DomainNet', 'CRIP_mean', 76.3)
tracker.log_result('DomainNet', 'CRIP_std', 1.5)
tracker.log_result('DomainNet', 'CRIP_vs_Baseline_pvalue', 0.001)
tracker.save()
```
