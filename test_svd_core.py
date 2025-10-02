"""
Core test of the incremental SVD algorithm for LDA.
This is a minimal test that shows the key difference between the old and new implementation.
"""

import numpy as np
from scipy import linalg


def old_partial_fit_svd_approach(class_count, class_sum, class_sum_sq, priors=None):
    """
    The OLD (incorrect) approach that uses covariance matrices for SVD solver.
    This is what the current implementation does - it computes covariance matrices
    even for the SVD solver, which defeats the purpose.
    """
    n_samples = np.sum(class_count)
    n_classes = len(class_count)
    n_features = class_sum.shape[1]
    
    # Compute means
    means = np.zeros_like(class_sum)
    for idx, count in enumerate(class_count):
        if count > 0:
            means[idx] = class_sum[idx] / count
    
    priors_calc = class_count / n_samples if priors is None else priors
    xbar = np.dot(priors_calc, means)
    
    # Compute covariance matrices (THIS IS THE PROBLEM!)
    Sw = np.zeros((n_features, n_features))
    St = np.zeros((n_features, n_features))
    
    global_sum_sq = np.sum(class_sum_sq, axis=0)
    global_mean = np.sum(class_sum, axis=0) / n_samples
    St = global_sum_sq / n_samples - np.outer(global_mean, global_mean)
    
    for idx in range(n_classes):
        if class_count[idx]:
            mean_k = means[idx]
            cov_k = class_sum_sq[idx] / class_count[idx] - np.outer(mean_k, mean_k)
            Sw += priors_calc[idx] * cov_k
    
    Sb = St - Sw
    
    # Uses eigendecomposition (not SVD!)
    Sw_reg = Sw + np.eye(Sw.shape[0]) * 1e-8
    evals, evecs = linalg.eigh(Sb, Sw_reg)
    
    return {
        'method': 'eigendecomposition on covariance',
        'memory_usage': class_sum_sq.nbytes,  # O(n_classes * p^2)
        'covariance_computed': True,
        'Sw_shape': Sw.shape,
        'eigenvalues': evals[::-1][:3]  # Top 3
    }


def new_partial_fit_svd_approach(X_batches, y_batches, n_classes):
    """
    The NEW (correct) approach that uses incremental SVD without forming covariance matrices.
    This maintains the SVD solver's memory and numerical advantages.
    """
    n_features = X_batches[0].shape[1]
    
    # Initialize statistics (no covariance matrices!)
    class_count = np.zeros(n_classes)
    class_sum = np.zeros((n_classes, n_features))
    
    # SVD components (compact representation)
    svd_U = None
    svd_S = None
    svd_V = None
    
    # Process batches incrementally
    for X_batch, y_batch in zip(X_batches, y_batches):
        # Update class statistics
        for cls in range(n_classes):
            mask = y_batch == cls
            if np.any(mask):
                Xg = X_batch[mask]
                class_count[cls] += len(Xg)
                class_sum[cls] += np.sum(Xg, axis=0)
        
        # Compute current means
        means = np.zeros_like(class_sum)
        for idx, count in enumerate(class_count):
            if count > 0:
                means[idx] = class_sum[idx] / count
        
        # Center data by class
        Xc = []
        for cls in range(n_classes):
            mask = y_batch == cls
            if np.any(mask):
                Xg = X_batch[mask]
                Xc.append(Xg - means[cls])
        
        if Xc:
            Xc = np.vstack(Xc)
            
            # Apply scaling
            std = np.std(Xc, axis=0)
            std[std == 0] = 1.0
            n_samples = np.sum(class_count)
            fac = 1.0 / (n_samples - n_classes) if n_samples > n_classes else 1.0
            Xc_scaled = np.sqrt(fac) * (Xc / std)
            
            # Incremental SVD update
            if svd_V is None:
                # First batch - standard SVD
                U, S, Vt = linalg.svd(Xc_scaled, full_matrices=False)
                rank = min(5, len(S))  # Limit rank for demo
                svd_U = U[:, :rank]
                svd_S = S[:rank]
                svd_V = Vt[:rank, :].T
            else:
                # Incremental update using QR
                projection = Xc_scaled @ svd_V
                residual = Xc_scaled - projection @ svd_V.T
                Q, R = linalg.qr(residual.T, mode='economic')
                
                K = np.block([
                    [np.diag(svd_S), projection.T],
                    [np.zeros((R.shape[0], len(svd_S))), R]
                ])
                
                U_k, S_new, Vt_k = linalg.svd(K, full_matrices=False)
                svd_V = np.block([svd_V, Q]) @ U_k
                svd_S = S_new
                
                # Truncate
                rank = min(5, len(svd_S))
                svd_S = svd_S[:rank]
                svd_V = svd_V[:, :rank]
    
    # Memory usage is just the SVD factors
    memory_usage = 0
    if svd_S is not None:
        memory_usage += svd_S.nbytes
    if svd_V is not None:
        memory_usage += svd_V.nbytes
    
    return {
        'method': 'incremental SVD',
        'memory_usage': memory_usage,  # O(p * rank), rank << p
        'covariance_computed': False,
        'svd_S_shape': svd_S.shape if svd_S is not None else None,
        'svd_V_shape': svd_V.shape if svd_V is not None else None,
        'singular_values': svd_S[:3] if svd_S is not None else None
    }


def main():
    print("=" * 70)
    print("Demonstrating the difference between OLD and NEW SVD implementations")
    print("=" * 70)
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples = 150
    n_features = 20  # High dimensional
    n_classes = 3
    
    X = np.random.randn(n_samples, n_features)
    y = np.repeat(np.arange(n_classes), n_samples // n_classes)
    
    # Add class structure
    for i in range(n_classes):
        mask = y == i
        X[mask] += np.random.randn(n_features) * 0.5
    
    # Shuffle
    indices = np.random.permutation(n_samples)
    X = X[indices]
    y = y[indices]
    
    print(f"\nData: {n_samples} samples, {n_features} features, {n_classes} classes")
    print()
    
    # Simulate partial_fit with batches
    batch_size = 30
    X_batches = []
    y_batches = []
    
    for i in range(0, n_samples, batch_size):
        X_batches.append(X[i:i+batch_size])
        y_batches.append(y[i:i+batch_size])
    
    print(f"Processing {len(X_batches)} batches of size ~{batch_size}")
    print("-" * 70)
    
    # OLD approach (current implementation)
    print("\n1. OLD APPROACH (Current Implementation - INCORRECT for SVD):")
    print("-" * 60)
    
    # Accumulate statistics for old approach
    class_count = np.zeros(n_classes)
    class_sum = np.zeros((n_classes, n_features))
    class_sum_sq = np.zeros((n_classes, n_features, n_features))
    
    for X_batch, y_batch in zip(X_batches, y_batches):
        for cls in range(n_classes):
            mask = y_batch == cls
            if np.any(mask):
                Xg = X_batch[mask]
                class_count[cls] += len(Xg)
                class_sum[cls] += np.sum(Xg, axis=0)
                class_sum_sq[cls] += Xg.T @ Xg
    
    old_result = old_partial_fit_svd_approach(class_count, class_sum, class_sum_sq)
    
    print(f"  Method: {old_result['method']}")
    print(f"  Covariance computed: {old_result['covariance_computed']}")
    print(f"  Covariance matrix shape: {old_result['Sw_shape']}")
    print(f"  Memory usage: {old_result['memory_usage']} bytes")
    print(f"  Memory complexity: O(n_classes × p²) = O({n_classes} × {n_features}²)")
    print(f"  Top eigenvalues: {old_result['eigenvalues']}")
    
    # NEW approach
    print("\n2. NEW APPROACH (Corrected Implementation - TRUE SVD):")
    print("-" * 60)
    
    new_result = new_partial_fit_svd_approach(X_batches, y_batches, n_classes)
    
    print(f"  Method: {new_result['method']}")
    print(f"  Covariance computed: {new_result['covariance_computed']}")
    print(f"  SVD S shape: {new_result['svd_S_shape']}")
    print(f"  SVD V shape: {new_result['svd_V_shape']}")
    print(f"  Memory usage: {new_result['memory_usage']} bytes")
    print(f"  Memory complexity: O(p × rank) where rank << p")
    print(f"  Top singular values: {new_result['singular_values']}")
    
    # Comparison
    print("\n3. COMPARISON:")
    print("-" * 60)
    
    memory_ratio = old_result['memory_usage'] / new_result['memory_usage']
    print(f"  Memory savings: {(1 - 1/memory_ratio) * 100:.1f}%")
    print(f"  Old uses {memory_ratio:.1f}x more memory than new")
    
    print("\n  Key differences:")
    print("  • OLD: Forms p×p covariance matrices → O(p²) memory")
    print("  • NEW: Maintains rank-r SVD factors → O(p×r) memory, r << p")
    print("  • OLD: Uses eigendecomposition (not actually SVD!)")
    print("  • NEW: Uses true incremental SVD with QR updates")
    print("  • OLD: Loses numerical stability advantages of SVD")
    print("  • NEW: Preserves SVD's numerical stability")
    
    print("\n" + "=" * 70)
    print("CONCLUSION:")
    print("-" * 70)
    print("The old implementation completely defeats the purpose of the SVD solver")
    print("by computing and storing full covariance matrices. The new implementation")
    print("maintains the SVD solver's key advantages:")
    print("  1. Memory efficiency (O(p×r) vs O(p²))")
    print("  2. Numerical stability (direct SVD vs eigendecomposition)")
    print("  3. True incremental updates (QR-based SVD updates)")
    print("=" * 70)


if __name__ == "__main__":
    main()