import os
from pathlib import Path
import subprocess
import matplotlib.colors
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
import itertools
import pandas as pd
import plotly.express as px
import plotly.subplots as sp
from plotly.graph_objects import Figure as PXFigure
from scipy.stats import pearsonr, ks_2samp, norm 
from sklearn.metrics import mean_squared_error

import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# Required for MIA 
from sklearn.metrics import accuracy_score
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Mute tensorflow warnings 
from tensorflow.keras.layers import Input, Dense    # type: ignore
from tensorflow.keras.models import Sequential      # type: ignore
from tensorflow.keras.optimizers import Adam        # type: ignore
from time import perf_counter 

import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import Callable, Dict, Any, Optional, Tuple, List

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def pre_process(vcf_path: str, processed_vcf_path: str) :
    """
    Pre-process a VCF file by replacing the content of the FILTER column with 'filter', the INFO column with 'info', the FORMAT column with 'GT', and retaining only the GT field in the samples columns.

    Parameters:
        - vcf_file_path (str) The path to the input VCF file.
        - output_vcf_file_path (str) The path to the output VCF file.
    """
    if not os.path.exists(vcf_path):
        raise FileNotFoundError(f"Input VCF file not found: {vcf_path}")

    with open(vcf_path, 'r') as input_file, open(processed_vcf_path, 'w') as output_file:
        for i, line in enumerate(input_file) :
            if i == 0 and line.startswith('##'):
                output_file.write(line)  # Write the first '##' line as-is

                # Generate and write the meta-information lines
                output_file.write("##FILTER=<ID=PASS,Description=\"All filters passed\">\n")
                output_file.write("##INFO=<ID=info,Number=.,Type=String,Description=\"Simplified INFO field\">\n")
                output_file.write("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype call\">\n")

            elif line.startswith('#CHROM'):
                output_file.write(line)  # Write the CHROM header line as-is
            elif not line.startswith('#'): #Process data line
                fields = line.strip().split('\t')
                fields[7] = 'info'  # Replace INFO column
                fields[8] = 'GT'    # Replace FORMAT column

                # Process sample columns to retain only GT field
                for i in range(9, len(fields)):
                    sample_fields = fields[i].split(':')
                    fields[i] = sample_fields[0]  # Keep only the GT field

                output_file.write('\t'.join(fields) + '\n')

    return os.path.abspath(processed_vcf_path)

def read_vcf(file: str) -> tuple:
    """
    Reads a VCF file and extracts the header, samples, and variant data.

    Parameters:
        - file (str) : The path to the VCF file to be read.

    Returns:
        - tuple: A tuple containing the `header` (list of str), `sample_ids` (list of str), and `variants` (list of list of str).
    """
    with open(file, 'r') as f:
        lines = f.readlines()
    header = [line for line in lines if line.startswith('#')]
    data = [line for line in lines if not line.startswith('#')]
    sample_ids = header[-1].strip().split('\t')[9:]
    variants = [line.strip().split('\t') for line in data]
    return header, sample_ids, variants

def calculate_vcf_stats(vcf_file_path: str):
    """
    Calculates statistics from a VCF file, including sample count, variant count,
    and genotype occurrences.

    Args:
        vcf_file_path: Path to the VCF file.

    Returns:
        tuple: A tuple containing:
            - int: Number of samples.
            - int: Total number of variants.
            - pandas.DataFrame: DataFrame with genotype counts.  Returns None if
              the file is invalid or empty.
    """
    num_samples = 0
    try:
        with open(vcf_file_path, 'r') as file:
            header_lines = []
            variants = []
            for line in file:
                if line.startswith('#'):
                    header_lines.append(line)
                else:
                    variants.append(line.strip().split('\t'))

        if not variants:  # Check if the VCF file has any variants
            return None, None, None

        # Extract sample names from the header (if available)
        sample_names = None
        for line in header_lines:
            if line.startswith("#CHROM"):
                sample_names = line.strip().split('\t')[9:]
                num_samples = len(sample_names)
                break
        
        if sample_names is None: # Handle cases where sample names are not in the header
            num_samples = len(variants[0]) - 9 if variants else 0 #infer from the first data line if present
            sample_names = [f"Sample_{i+1}" for i in range(num_samples)] #generate generic sample names


        num_variants = len(variants)

        genotype_counts = Counter()
        for variant in variants:
            for sample in variant[9:]:
                gt = sample.split(':')[0]  # Extract genotype
                genotype_counts[gt] += 1

        # Create a Pandas DataFrame for genotype counts
        df = pd.DataFrame(list(genotype_counts.items()), columns=['Genotype', 'Count'])

        print(f"Number of samples: {num_samples}")
        print(f"Total number of variants: {num_variants}")
        print("Genotype counts:")
        # print(df)

        fig = px.pie(df, names='Genotype', values='Count', title='Genotype Occurrences')
        # Update the layout to place the legend on top of the plot
        fig.update_layout(
            legend=dict(
                orientation="h",  # Horizontal orientation for readability
                yanchor="bottom", # Anchor the bottom of the legend to the specified y-coordinate
                y=1.02,           # Position slightly above the top edge of the plot area (1.0)
                xanchor="center", # Anchor the center of the legend to the specified x-coordinate
                x=0.5             # Center position horizontally
            )
        )
        fig.show()

        return num_samples, num_variants, df

    except FileNotFoundError:
        print(f"Error: VCF file not found at {vcf_file_path}")
        return None, None, None
    except Exception as e: # Catch other potential exceptions during file processing
        print(f"An error occurred while processing the VCF file: {e}")
        return None, None, None

def calculate_vcf_genetic_distance(vcf_file_path: str) -> Optional[pd.DataFrame]:
    """
    Reads a VCF file and computes the pairwise genetic difference matrix 
    using the optimized NumPy and encoding pipeline.

    Args:
        vcf_file_path: Path to the VCF file.

    Returns:
        Optional[pd.DataFrame]: A DataFrame (matrix) where D[i, j] is the 
                                number of differing positions between Sample i and Sample j.
                                Returns None on failure or empty file.
    """
    print(f"Starting analysis for VCF: {vcf_file_path}")
    
    # 1. Read VCF and extract data
    _, sample_names, variants_data = read_vcf(vcf_file_path)

    if not sample_names or not variants_data:
        print("⚠️ Warning: Could not read sample names or variant data.")
        return None

    # --- Data Processing and Calculation ---
    
    num_samples = len(sample_names)
    num_variants = len(variants_data)

    if num_samples != len(set(sample_names)):
        print("❌ CRITICAL ERROR: Duplicate sample IDs detected. Matrix creation will fail or be corrupted.")
        return None
    
    print(f"✅ VCF Parsed: {num_variants} variants across {num_samples} samples.")

    try:
        # 2. Extract Genotype Matrix (Num_Samples, Num_Variants)
        genotype_matrix_str = extract_genotype_matrix(variants_data)
        
        if genotype_matrix_str.shape[0] != num_samples:
            print(f"❌ CRITICAL ERROR: Genotype matrix has {genotype_matrix_str.shape[0]} rows, but {num_samples} samples were found in the header.")
            return None
        
        # 3. Encode Genotypes (Missing -> -1, others -> unique integer codes)
        encoded_matrix = encode_genotypes(genotype_matrix_str)
        
        # 4. Calculate Pairwise Differences (Optimized NumPy)
        diff_data = np.zeros((num_samples, num_samples), dtype=int)

        for i in range(num_samples):
            for j in range(i + 1, num_samples):
                gt_i = encoded_matrix[i, :]
                gt_j = encoded_matrix[j, :]

                # Create a mask for positions that are called (not -1) in BOTH samples
                valid_positions = (gt_i != -1) & (gt_j != -1)
                
                # Count where the called genotypes differ
                differences = np.sum((gt_i[valid_positions] != gt_j[valid_positions]))
                
                # Populate the symmetric difference matrix
                diff_data[i, j] = differences
                diff_data[j, i] = differences

        # 5. Create the final DataFrame
        distance_df = pd.DataFrame(diff_data, index=sample_names, columns=sample_names)
        
        print(f"✅ Calculation Complete. Distance matrix shape: {distance_df.shape}")
        return distance_df

    except Exception as e:
        print(f"❌ An error occurred during matrix processing: {e}")
        return None

def calculate_vcf_absolute_distance(vcf_file_path: str) -> Optional[pd.DataFrame]:
    """
    Reads a VCF file and computes the pairwise distance matrix across all variant sites.
    The encoded value for missing data (-1) is treated as a unique genotype,
    meaning:
    - -1 vs -1 = 0 difference (match)
    - -1 vs 0 = 1 difference (mismatch)
    - 0 vs 1 = 1 difference (mismatch)

    Args:
        vcf_file_path: Path to the VCF file.

    Returns:
        Optional[pd.DataFrame]: The distance matrix where all positions are compared.
    """
    print(f"Starting strict all-site distance calculation for VCF: {vcf_file_path}")
    
    # 1. Read VCF and extract data
    try:
        _, sample_names, variants_data = read_vcf(vcf_file_path)
        if not sample_names or not variants_data:
            print("⚠️ Warning: Could not read sample names or variant data.")
            return None
            
        genotype_matrix_str = extract_genotype_matrix(variants_data)
        encoded_matrix = encode_genotypes(genotype_matrix_str)
        
    except Exception as e:
        print(f"❌ An error occurred during VCF processing: {e}")
        return None

    num_samples = len(sample_names)
    
    # 2. The core logic is to use the encoded matrix AS IS (including -1 for missing)

    try:
        # 3. Initialize the distance matrix
        strict_diff_data = np.zeros((num_samples, num_samples), dtype=int)
        
        # 4. Loop and calculate differences across the raw encoded matrix
        for i in range(num_samples):
            for j in range(i + 1, num_samples):
                gt_i = encoded_matrix[i, :]
                gt_j = encoded_matrix[j, :]

                # The strict comparison: If the encoded values are not identical, 
                # count it as a difference. 
                differences = np.sum(gt_i != gt_j)
                
                # Populate the symmetric matrix
                strict_diff_data[i, j] = strict_diff_data[j, i] = differences

        # 5. Create final DataFrame
        strict_diff_df = pd.DataFrame(strict_diff_data, index=sample_names, columns=sample_names)
        
        print("✅ Strict all-site distance matrix generated.")
        return strict_diff_df

    except Exception as e:
        print(f"❌ An error occurred during matrix processing: {e}")
        return None

def summarize_distance_matrix(distance_matrix: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculates the Max, Min (non-zero), and Average pairwise genetic distances 
    from a distance matrix, excluding self-comparisons (the diagonal).

    Args:
        distance_matrix: A symmetric pandas DataFrame where rows/columns are sample IDs 
                         and values are pairwise genetic distances (raw differences).

    Returns:
        Dict[str, Any]: A dictionary containing the calculated summary statistics.
    """
    if distance_matrix.empty:
        print("Error: Input distance matrix is empty.")
        return {}

    # 1. Get the NumPy array values and size
    np_matrix = distance_matrix.values
    N = np_matrix.shape[0]

    # 2. Create a mask to select only the off-diagonal elements
    diagonal_mask = np.eye(N, dtype=bool) 
    
    # Select all off-diagonal differences (the set of true pairwise comparisons, includes duplicates A vs B and B vs A)
    off_diagonal_diffs = np_matrix[~diagonal_mask] 
    
    # --- Calculate Statistics ---

    # Max Distance
    max_distance = off_diagonal_diffs.max()

    # Min Distance (Non-Zero): Filter out any 0s that might remain after masking
    non_zero_diffs = off_diagonal_diffs[off_diagonal_diffs > 0]
    min_distance = non_zero_diffs.min() if non_zero_diffs.size > 0 else 0 

    # Average Distance (Calculated correctly over all off-diagonal elements)
    avg_distance = off_diagonal_diffs.mean()
    
    # --- Print Results and Biological Interpretation (Removed **) ---
    
    print("\n--- Genetic Diversity Summary ---")
    
    # Max Distance
    print(f"Max Pairwise Distance: {int(max_distance)}")
    # print("   * Interpretation: This value represents the largest genetic difference observed between any two distinct samples in the entire dataset. It defines the maximum range of diversity present.")

    # Min Distance
    print(f"Min Pairwise Distance (Non-Zero): {int(min_distance)}")
    # if min_distance == 0:
    #     print("   * Interpretation: A minimum non-zero distance of 0 indicates the presence of exact genetic duplicates in the dataset (Distance=0 off-diagonal).")
    # else:
    #     print("   * Interpretation: This value represents the smallest genetic difference observed between any two non-identical samples. It is a measure of the closest genetic relationship above identity.")

    # Average Distance
    print(f"Average Pairwise Distance: {round(avg_distance, 2)}")
    # print("   * Interpretation: This is the mean genetic distance across all unique sample pairs. It provides a measure of the overall level of genetic diversity and divergence in the entire population or sample set.")
    # print("-----------------------------------")

    return {
        "max_distance": int(max_distance),
        "min_distance_nonzero": int(min_distance),
        "avg_distance": round(avg_distance, 2)
    }

def visualize_distance_heatmap(distance_df: pd.DataFrame, title: str = "Pairwise Genetic Distance Heatmap") -> Optional[PXFigure]:
    """
    Generates an interactive Plotly heatmap from a pairwise distance matrix DataFrame.

    The heatmap visually represents the genetic distance (number of differing positions) 
    between every pair of samples.

    Args:
        distance_df: The DataFrame output from calculate_vcf_genetic_distance.
        title: The title for the heatmap visualization.

    Returns:
        Optional[plotly.express.imshow]: The Plotly figure object, or None if the DataFrame is invalid.
    """
    if distance_df.empty:
        print("Error: The distance DataFrame is empty.")
        return None

    # The colorscale should typically be reversed so that:
    # LOW values (low genetic distance/high similarity) are a COOL color (e.g., blue/green)
    # HIGH values (high genetic distance/low similarity) are a WARM color (e.g., red)
    
    try:
        fig = px.imshow(
            distance_df.values,
            x=distance_df.columns,
            y=distance_df.index,
            color_continuous_scale='plasma_r', # 'plasma_r' is an effective, high-contrast, reversed colorscale
            aspect="equal", # Ensures cells are square
            title=title,
            labels=dict(x="Sample IDs", y="Sample IDs", color="Genetic Distance (Differences)"),
            text_auto=False # Set to True to display values inside the cells for small matrices
        )

        # Update layout for better appearance and interactivity
        fig.update_xaxes(side="top")
        fig.update_layout(
            hovermode="closest",
            autosize=True,
            # Add margin for labels
            margin=dict(l=10, r=10, t=50, b=10) 
        )
        fig.show() 
        return fig
    
    except Exception as e:
        print(f"An error occurred during Plotly visualization: {e}")
        return None

def visualize_genotype_matrix_v2(
    vcf_file_path: str, 
    title: str = "Genotype Heatmap (Samples vs. Variants)", 
    # cmap_colors: List[str] = ['#440154', '#21908d', '#fde725'], # Default colors for [0, 1, 2]
    cmap_colors: List[str] = [ '#0088D1', '#FFB200','#D63C3C'],
    figsize: Tuple[int, int] = (12, 8)
) -> Optional[Figure]:
    """
    Parses a VCF file, transforms the genotype data into a numerical dosage matrix,
    and visualizes it as a heatmap with a discrete color mapping for dosage (0, 1, 2).
    
    The resulting image is a 'square model' where each pixel represents 
    the genotype dosage (0, 1, 2) for a specific variant in a specific sample.

    Args:
        vcf_file_path: Path to the VCF file.
        title: Title for the heatmap plot.
        cmap_colors: List of 3 color strings for dosages [0, 1, 2].
        figsize: Tuple specifying the figure size (width, height).

    Returns:
        Optional[Figure]: The Matplotlib Figure object, or None if input is invalid or an error occurs.
    """
    
    variants_data: List[List[str]] = []
    sample_names: Optional[List[str]] = None

    # 1. Parse the VCF file to get variants_data and sample_names
    try:
        with open(vcf_file_path, 'r') as file:
            for line in file:
                if line.startswith('##'):
                    continue
                
                if line.startswith('#CHROM'):
                    sample_names = line.strip().split('\t')[9:]
                    continue
                
                parts = line.strip().split('\t')
                if len(parts) > 9:
                    variants_data.append(parts)
        
        if not variants_data: 
            return None
        if sample_names is None:
            # Infer sample count if header line is missing
            num_samples_inferred = len(variants_data[0]) - 9
            sample_names = [f"Sample_{i+1}" for i in range(num_samples_inferred)]

    except Exception as e:
        print(f"An error occurred during VCF parsing: {e}")
        return None

    # 2. Extract and Encode Genotype Matrix
    # NOTE: These functions must be defined/imported elsewhere (e.g., from chris_sdg)
    genotype_str_matrix = extract_genotype_matrix(variants_data) 
    dosage_matrix = encode_genotype_dosage(genotype_str_matrix)
    
    if dosage_matrix is None or dosage_matrix.size == 0: 
        return None

    # Create a DataFrame
    if sample_names and len(sample_names) == dosage_matrix.shape[0]:
        df_viz = pd.DataFrame(dosage_matrix, index=sample_names)
    else:
        df_viz = pd.DataFrame(dosage_matrix)

    # 3. Define Discrete Colormap and Normalization
    
    # Create a colormap instance from the list of colors
    cmap = matplotlib.colors.ListedColormap(cmap_colors)
    
    # Define the boundaries for the colors: 0, 1, 2, 3 
    # This creates 3 color segments: [0, 1), [1, 2), [2, 3)
    bounds = [0, 1, 2, 3] 
    
    # Create the normalization object
    norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N)

    # 4. Initialize the Plot
    fig, ax = plt.subplots(figsize=figsize)
    

    # 5. Create the Heatmap
    try:
        sns.heatmap(
            df_viz,
            cmap=cmap, # Use the new discrete colormap
            norm=norm, # Apply the normalization object
            linewidths=0,
            linecolor='white',
            square=False,
            # Center ticks on the middle of the color segments [0, 1, 2]
            cbar_kws={
                "ticks": [0.5, 1.5, 2.5], 
                "label": "Genotype Dosage",
                "orientation": "vertical"
            },
            ax=ax
        )
        
        # Manually set the color bar labels to match the dosage values
        cbar = ax.collections[0].colorbar
        cbar.set_ticklabels(['0 (Ref/Ref)', '1 (Het)', '2 (Alt/Alt)']) # type: ignore

    except Exception as e:
        print(f"Error during heatmap generation: {e}")
        return None
    
    # 6. Final Touches
    ax.set_title(title)
    ax.set_xlabel(f"Variant Index (Total: {df_viz.shape[1]})")
    ax.set_ylabel(f"Sample ID (Total: {df_viz.shape[0]})")
    
    # Conditionally handle Y-axis labels (Sample IDs)
    num_samples = df_viz.shape[0]
    
    if num_samples > 100: 
        # Too many samples, suppress labels for readability
        ax.set_yticks([])
    elif sample_names:
        # Explicitly set the tick LOCATIONS 
        tick_locations = np.arange(num_samples) + 0.5
        
        ax.set_yticks(tick_locations)
        ax.set_yticklabels(sample_names, rotation=0, fontsize=8)


    # Conditionally remove X-axis ticks
    if df_viz.shape[1] > 500:
        ax.set_xticks([])

    plt.tight_layout()
    return fig

def encode_genotype_dosage(genotype_matrix: np.ndarray) -> Optional[np.ndarray]:
    """
    Encodes a genotype matrix into a numerical dosage representation (0, 1, 2).
    
    This encoding counts the number of alternate (minor) alleles, assuming biallelic sites:
    '0/0', '0|0', etc. (Ref/Ref) -> 0 minor alleles
    '0/1', '1|0', etc. (Heterozygous) -> 1 minor allele
    '1/1', '1|1', etc. (Alt/Alt) -> 2 minor alleles
    Missing genotypes (./., .|., etc.) are encoded as NaN for proper statistical handling.

    Parameters:
        - genotype_matrix (np.ndarray) : A 2D NumPy array (Samples x Variants) of genotype strings.

    Returns:
        - Optional[np.ndarray] : A 2D NumPy array (Samples x Variants) of float (0.0, 1.0, 2.0, or NaN).
    """
    if genotype_matrix is None or genotype_matrix.size == 0:
        return None

    # Initialize with NaN (for missing data)
    dosage_matrix = np.full(genotype_matrix.shape, np.nan, dtype=float)

    # 1. Define the mapping logic for dosage (sum of alleles)
    def get_dosage(gt_string: str) -> float:
        if gt_string in ('./.', '.|.'):
            return np.nan
        
        # Split by both phased (|) and unphased (/) separators
        separator = '/' if '/' in gt_string else '|'
        try:
            # Check for a single dot in VCF 4.3 which means 'no call'
            if '.' in gt_string and separator in gt_string:
                return np.nan
            
            alleles = [int(a) for a in gt_string.split(separator)]
            
            # The dosage is the sum of alternate alleles (where '1' is alternate)
            return float(sum(alleles))
            
        except ValueError:
            # Catch non-numeric alleles, often seen in multiallelic sites (e.g., '1/2')
            # For simplicity, we treat complex/non-standard calls as missing data (NaN)
            return np.nan

    # 2. Vectorize the function for fast application across the NumPy array
    vectorized_dosage = np.vectorize(get_dosage, otypes=[float])
    
    # 3. Apply the function to the entire matrix
    dosage_matrix = vectorized_dosage(genotype_matrix)
    
    return dosage_matrix

def visualize_genotype_matrix( vcf_file_path: str, title: str = "Genotype Heatmap (Samples vs. Variants)", cmap: str = "viridis", figsize: Tuple[int, int] = (12, 8)) -> Optional[Figure]:
    """
    Parses a VCF file, transforms the genotype data into a numerical dosage matrix,
    and visualizes it as a heatmap.
    
    The resulting image is a 'square model' where each pixel represents 
    the genotype dosage (0, 1, 2) for a specific variant in a specific sample.

    Args:
        vcf_file_path: Path to the VCF file.
        title: Title for the heatmap plot.
        cmap: Matplotlib colormap to use (e.g., 'viridis', 'RdBu', 'binary').
              'viridis' (default) is good for sequential data.
              'RdBu' (Red-Blue) is good for diverging (e.g., highlighting 1 vs 0/2).
              'Greys' or 'binary' for black/white.
        figsize: Tuple specifying the figure size (width, height).

    Returns:
        Optional[Figure]: The Matplotlib Figure object, or None if input is invalid or an error occurs.
    """
    
    variants_data: List[List[str]] = []
    sample_names: Optional[List[str]] = None

    # 1. Parse the VCF file to get variants_data and sample_names
    try:
        with open(vcf_file_path, 'r') as file:
            for line in file:
                if line.startswith('##'):
                    continue
                
                if line.startswith('#CHROM'):
                    sample_names = line.strip().split('\t')[9:]
                    continue
                
                parts = line.strip().split('\t')
                if len(parts) > 9:
                    variants_data.append(parts)
        
        if not variants_data: 
            return None
        if sample_names is None:
            num_samples_inferred = len(variants_data[0]) - 9
            sample_names = [f"Sample_{i+1}" for i in range(num_samples_inferred)]

    except Exception as e:
        print(f"An error occurred during VCF parsing: {e}")
        return None

    # 2. Extract and Encode Genotype Matrix
    genotype_str_matrix = extract_genotype_matrix(variants_data)
    dosage_matrix = encode_genotype_dosage(genotype_str_matrix)
    
    if dosage_matrix is None or dosage_matrix.size == 0: 
        return None

    # Create a DataFrame
    if sample_names and len(sample_names) == dosage_matrix.shape[0]:
        df_viz = pd.DataFrame(dosage_matrix, index=sample_names)
    else:
        df_viz = pd.DataFrame(dosage_matrix)

    # 3. Initialize the Plot
    fig, ax = plt.subplots(figsize=figsize)
    

    # 4. Create the Heatmap
    try:
        sns.heatmap(
            df_viz,
            cmap=cmap,
            linewidths=0,
            linecolor='white',
            square=False,
            cbar_kws={"ticks": [0, 1, 2], "label": "Genotype Dosage (0: Ref/Ref, 1: Het, 2: Alt/Alt)"},
            vmin=0,
            vmax=2,
            ax=ax
        )
    except Exception as e:
        print(f"Error during heatmap generation: {e}")
        return None
    
    # 5. Final Touches
    ax.set_title(title)
    ax.set_xlabel(f"Variant Index (Total: {df_viz.shape[1]})")
    ax.set_ylabel(f"Sample ID (Total: {df_viz.shape[0]})")
    
    # Conditionally handle Y-axis labels (Sample IDs) - FIX APPLIED HERE
    num_samples = df_viz.shape[0]
    
    if num_samples > 100: 
        # Too many samples, suppress labels for readability
        ax.set_yticks([])
    elif sample_names:
        # ** FIX: Explicitly set the tick LOCATIONS **
        # Tick locations are centered on each cell (0.5, 1.5, 2.5, ...)
        tick_locations = np.arange(num_samples) + 0.5
        
        ax.set_yticks(tick_locations)
        ax.set_yticklabels(sample_names, rotation=0, fontsize=8)


    # Conditionally remove X-axis ticks
    if df_viz.shape[1] > 500:
        ax.set_xticks([])

    plt.tight_layout()
    return fig

def extract_genotype_matrix(variants: list) -> np.ndarray:
    """
    Extracts the genotype matrix from the variant data.

    Parameters:
        - variants (list of list of str) : The variant data extracted from a VCF file.

    Returns:
        - np.ndarray: A 2D NumPy array representing the genotype matrix, where rows correspond to samples and columns correspond to variants.
    """
    genotype_matrix = []
    for variant in variants:
        genotypes = []
        for sample in variant[9:]:
            gt = sample.split(':')[0]
            genotypes.append(gt)
        genotype_matrix.append(genotypes)
    return np.array(genotype_matrix).T

def encode_genotypes(genotype_matrix: np.ndarray) -> np.ndarray:
    """
    Encodes a genotype matrix into numerical representation, preserving phasing information.
    
    This function transforms a matrix of genotype strings (e.g., "0/0", "0/1", "1|0", "./.")
    into a numerical matrix.  Unphased genotypes (using '/') are encoded such that the
    order of alleles does not matter (0/1 is the same as 1/0). Phased genotypes (using '|')
    are encoded distinctly, preserving allele order. Missing genotypes ("./.") are encoded as -1.

    Parameters:
        - genotype_matrix (np.ndarray) : A 2D NumPy array representing the genotype matrix.

    Returns:
        - np.ndarray : A 2D NumPy array representing the encoded genotype matrix.
    """
    
    encoded_matrix = np.full(genotype_matrix.shape, -1, dtype=int)  # Initialize with -1

    for i in range(genotype_matrix.shape[0]):  # Iterate over samples
        for j in range(genotype_matrix.shape[1]):  # Iterate over variants
            gt = genotype_matrix[i, j]
            if gt == './.':
                continue

            separator = '/' if '/' in gt else '|'
            alleles_str = gt.split(separator)

            if len(alleles_str) != 2:
                continue

            try:
                allele1 = int(alleles_str[0])
                allele2 = int(alleles_str[1])

                if separator == '/':  # Unphased: Store as usual
                    sorted_alleles = sorted([allele1, allele2])
                    encoded_matrix[i, j] = sorted_alleles[0] * 10 + sorted_alleles[1]
                else:  # Phased: Store with a flag in the hundreds place
                    encoded_matrix[i, j] = allele1 * 10 + allele2 + 100  # 100+ means phased

            except ValueError:
                continue

    return encoded_matrix

def decode_genotypes(encoded_matrix: np.ndarray) -> np.ndarray:
    """
    Decodes the numerical genotype matrix back to the original genotype format.

    Parameters:
        - encoded_matrix (np.ndarray) : A 2D NumPy array representing the encoded genotype matrix.

    Returns:
        - np.ndarray: A 2D NumPy array representing the decoded genotype matrix.
    """
    decoded_matrix = np.empty(encoded_matrix.shape, dtype=object)

    for i in range(encoded_matrix.shape[0]):
        for j in range(encoded_matrix.shape[1]):
            value = encoded_matrix[i, j]
            if value == -1:
                decoded_matrix[i, j] = './.'
            else:
                is_phased = value >= 100  # Check for phasing flag
                if is_phased:
                    value -= 100  # Remove the phasing flag
                    separator = '|'
                else:
                    separator = '/'

                allele1 = value // 10
                allele2 = value % 10
                decoded_matrix[i, j] = f'{allele1}{separator}{allele2}'

    return decoded_matrix

def write_vcf(output_file: str, header: list, samples: list, variants: list, synthetic_genotypes: np.ndarray, encoded: bool = True) -> str:
    """
    Writes the synthetic genotypes to a new VCF file.

    Parameters:
        - output_file (str) : The path to the output VCF file.
        - header (list of str) : The header lines from the original VCF file.
        - samples (list of str) : The sample names from the original VCF file.
        - variants (list of list of str) : The variant data from the original VCF file.
        - synthetic_genotypes (np.ndarray) : A 2D NumPy array representing the synthetic genotype matrix.
        - encoded (bool, optional) :  Indicates whether the `synthetic_genotypes`  matrix is encoded. If True (the default), the matrix contains numerical representations of genotypes (e.g., 0, 1, 2 for 0/0, 0/1, 1/1, and -1 for ./. ). If False, the matrix contains string representations of genotypes (e.g., "0/0", "0/1", "1/1", "./."). Defaults to True.
    Returns:
        - str: The absolute path to the output VCF file.
    """
    decoded_genotypes = decode_genotypes(synthetic_genotypes) if encoded else synthetic_genotypes
    with open(output_file, 'w') as f:
        for line in header:
            f.write(line)
        for i, variant in enumerate(variants) :
            new_variant = variant[:9] + list(decoded_genotypes[:, i])
            f.write('\t'.join(new_variant) + '\n')
    return os.path.abspath(output_file)

class Generator(nn.Module) :
    def __init__(self, latent_dim, n_variants) :
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, n_variants),
            nn.Tanh()
        )

    def forward(self, z) :
        return self.model(z)

class Discriminator(nn.Module) :
    def __init__(self, n_variants) :
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(n_variants, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x) :
        return self.model(x)

def train_gan(generator, discriminator, genotype_matrix, latent_dim, epochs=10000, batch_size=64, lr_g=0.0002, lr_d=0.00005) :
    # Initialize BCELoss, it remains on CPU/host memory
    criterion = nn.BCELoss()
    optimizer_g = optim.Adam(generator.parameters(), lr=lr_g)
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr_d)

    loss_dict = {}
    
    # MODIFICATION 1: Initialize loss tensors on the DEVICE
    g_loss = torch.tensor(0.0, device=DEVICE) 
    d_loss = torch.tensor(0.0, device=DEVICE)

    # MODIFICATION 2: Define constant label tensors once and move to device
    # Using 0.9 for label smoothing on the real label
    real_labels = torch.ones(batch_size, 1, device=DEVICE) * 0.9 
    fake_labels = torch.zeros(batch_size, 1, device=DEVICE)
    
    # MODIFICATION 3: Add print statement for debugging
    print(f"Starting GAN training on device: {DEVICE}") 
    
    for epoch in range(epochs) :
        for _ in range(2) :  # Train generator more frequently
            # Train generator
            optimizer_g.zero_grad()
            
            # MODIFICATION 4: Create noise tensor directly on DEVICE
            noise = torch.randn(batch_size, latent_dim, device=DEVICE)
            
            fake_genotypes = generator(noise)
            # Use pre-moved 'real_labels' tensor
            g_loss = criterion(discriminator(fake_genotypes), real_labels)
            g_loss.backward()
            optimizer_g.step()

        # Train discriminator
        idx = np.random.randint(0, genotype_matrix.shape[0], batch_size)
        
        # MODIFICATION 5: Move real_genotypes (from numpy array) to DEVICE
        real_genotypes = torch.tensor(genotype_matrix[idx], dtype=torch.float32, device=DEVICE)
        
        # MODIFICATION 6: Create noise tensor directly on DEVICE
        noise = torch.randn(batch_size, latent_dim, device=DEVICE)
        
        # Generator is already on DEVICE
        fake_genotypes = generator(noise)
        
        optimizer_d.zero_grad()
        
        # MODIFICATION 7: Ensure noise for real data is created on DEVICE
        real_noise = 0.05 * torch.randn_like(real_genotypes, device=DEVICE)
        # Calculate real loss using pre-moved 'real_labels' tensor
        real_loss = criterion(discriminator(real_genotypes + real_noise), real_labels)
        
        # MODIFICATION 8: Ensure noise for fake data is created on DEVICE
        fake_noise = 0.05 * torch.randn_like(fake_genotypes, device=DEVICE)
        # Calculate fake loss using pre-moved 'fake_labels' tensor
        fake_loss = criterion(discriminator(fake_genotypes.detach() + fake_noise), fake_labels)
        
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_d.step()

        if epoch % 1000 == 0:
            # MODIFICATION 9: Use .item() to safely pull scalar loss values back to CPU for storage/printing
            loss_dict[epoch] = {'D_loss': d_loss.item(), 'G_loss': g_loss.item()}
            # print(f"{epoch} [D loss: {d_loss.item()}] [G loss: {g_loss.item()}]")

    return loss_dict

def train_gan_balanced(generator, discriminator, genotype_matrix, latent_dim, epochs=10000, batch_size=64, lr_g=0.0005, lr_d=0.00001) :
    # Use BCEWithLogitsLoss for numerical stability after removing Sigmoid from the model
    # criterion = nn.BCEWithLogitsLoss()
    # Initialize BCELoss, it remains on CPU/host memory
    criterion = nn.BCELoss()
    optimizer_g = optim.Adam(generator.parameters(), lr=lr_g)
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr_d)

    loss_dict = {}
    
    # MODIFICATION 1: Initialize loss tensors on the DEVICE
    g_loss = torch.tensor(0.0, device=DEVICE) 
    d_loss = torch.tensor(0.0, device=DEVICE)
    
    # MODIFICATION 2: Define constant label tensors once and move to device
    # Using 0.9 for label smoothing on the real label
    real_labels = torch.ones(batch_size, 1, device=DEVICE) * 0.9 
    fake_labels = torch.zeros(batch_size, 1, device=DEVICE)
    
    # MODIFICATION 3: Add print statement for debugging
    print(f"Starting GAN Balanced training on device: {DEVICE}") 

    # Calculate class weights (This remains CPU/Numpy heavy)
    unique, counts = np.unique(genotype_matrix, return_counts=True)
    class_weights = {k: 1.0 / v for k, v in zip(unique, counts)}
    weights = np.array([class_weights[gt] for gt in genotype_matrix.flatten()])
    weights = weights.reshape(genotype_matrix.shape)
    
    for epoch in range(epochs) :
        for _ in range(2) :  # Train generator more frequently
            # Train generator
            optimizer_g.zero_grad()
            
            # MODIFICATION 4: Create noise tensor directly on DEVICE
            noise = torch.randn(batch_size, latent_dim, device=DEVICE)
            
            fake_genotypes = generator(noise)
            # Use pre-moved 'real_labels' tensor
            g_loss = criterion(discriminator(fake_genotypes), real_labels)
            g_loss.backward()
            optimizer_g.step()

        # Train discriminator
        idx = np.random.randint(0, genotype_matrix.shape[0], batch_size)
        
        # MODIFICATION 5: Move real_genotypes (from numpy array) to DEVICE
        real_genotypes = torch.tensor(genotype_matrix[idx], dtype=torch.float32, device=DEVICE)
        
        # real_weights = torch.tensor(weights[idx], dtype=torch.float32, device=DEVICE)
        
        # MODIFICATION 6: Create noise tensor directly on DEVICE
        noise = torch.randn(batch_size, latent_dim, device=DEVICE)
        
        # Generator is already on DEVICE
        fake_genotypes = generator(noise)
        
        optimizer_d.zero_grad()
        
        # MODIFICATION 7: Ensure noise for real data is created on DEVICE
        real_noise = 0.05 * torch.randn_like(real_genotypes, device=DEVICE)
        # Calculate real loss using pre-moved 'real_labels' tensor
        real_loss = criterion(discriminator(real_genotypes + real_noise), real_labels)
        
        # MODIFICATION 8: Ensure noise for fake data is created on DEVICE
        fake_noise = 0.05 * torch.randn_like(fake_genotypes, device=DEVICE)
        # Calculate fake loss using pre-moved 'fake_labels' tensor
        fake_loss = criterion(discriminator(fake_genotypes.detach() + fake_noise), fake_labels)
        
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_d.step()

        # Weight clipping for discriminator
        # for p in discriminator.parameters():
        #     p.data.clamp_(-0.01, 0.01)

        if epoch % 1000 == 0:
            # MODIFICATION 9: Use .item() to safely pull scalar loss values back to CPU for storage/printing
            loss_dict[epoch] = {'D_loss': d_loss.item(), 'G_loss': g_loss.item()}
            # print(f"{epoch} [D loss: {d_loss.item()}] [G loss: {g_loss.item()}]")
            
    return loss_dict


def generate_synthetic_genotypes_gan_v1(generator, latent_dim, n_samples) :
    noise = torch.randn(n_samples, latent_dim)
    synthetic_genotypes = generator(noise).detach().numpy()
    synthetic_genotypes = np.round(synthetic_genotypes).astype(int)
    return synthetic_genotypes

def generate_synthetic_genotypes_gan(generator, latent_dim, n_samples, batch_size=64):  # Added batch_size parameter
    synthetic_genotypes = []
    num_batches = (n_samples + batch_size - 1) // batch_size  # Calculate number of batches

    for i in range(num_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, n_samples)  # Handle last batch
        current_batch_size = end - start

        # MODIFICATION 1: Move noise to DEVICE
        noise = torch.randn(current_batch_size, latent_dim, device=DEVICE) 
        
        # MODIFICATION 2: Move output back to CPU before .numpy()
        genotypes_batch = generator(noise).detach().cpu().numpy()
        
        genotypes_batch = np.round(genotypes_batch).astype(int)
        synthetic_genotypes.extend(genotypes_batch) # changed from append to extend

    return np.array(synthetic_genotypes)  # Convert to numpy array at the end

def count_genotypes_from_vcf(vcf_file_path: str) :
    """
    Counts the occurrences of different genotypes in a VCF file and prints the counts.

    Parameters:
        - vcf_file_path (str) : The path to the VCF file.
    """
    def parse_vcf(vcf_file_path: str) -> list:
        """
        Parses the VCF file and extracts the variant data.

        Parameters:
        - vcf_file_path (str) : The path to the VCF file.

        Returns:
        - list of list of str: The variant data extracted from the VCF file.
        """
        variants = []
        with open(vcf_file_path, 'r') as file:
            for line in file:
                if not line.startswith('#') :
                    variants.append(line.strip().split('\t'))
        return variants

    def count_genotype_occurrences(variants: list) -> dict:
        """
        Counts the occurrences of different genotypes in the variant data.

        Parameters:
        - variants (list of list of str) : The variant data extracted from a VCF file.

        Returns:
        - dict: A dictionary with genotypes as keys and their counts as values.
        """
        genotype_counts = Counter()
        for variant in variants:
            for sample in variant[9:]:
                gt = sample.split(':')[0]
                genotype_counts[gt] += 1
        return genotype_counts

    def print_genotype_counts(genotype_counts: dict) :
        """
        Prints the genotype counts in the desired format.

        Parameters:
        - genotype_counts (dict) : A dictionary with genotypes as keys and their counts as values.
        """
        for genotype, count in genotype_counts.items() :
            print(f"{genotype} = {count}")

    # Parse the VCF file
    variants = parse_vcf(vcf_file_path)
    # Count the genotype occurrences
    genotype_counts = count_genotype_occurrences(variants)
    # Print the genotype counts
    print_genotype_counts(genotype_counts)

def calculate_genotype_frequencies(genotype_matrix: np.ndarray) -> list:
    """
    Calculates the genotype frequencies for each variant in the genotype matrix.

    Parameters:
        - genotype_matrix (np.ndarray) : A 2D NumPy array representing the genotype matrix.

    Returns:
        - list of dict: A list of dictionaries, where each dictionary represents the frequency of each genotype for a variant.
    """
    frequencies = []
    for i in range(genotype_matrix.shape[1]) :
        unique, counts = np.unique(genotype_matrix[:, i], return_counts=True)
        freq_dict = dict(zip(unique, counts / len(genotype_matrix)))
        frequencies.append(freq_dict)
    return frequencies

def calculate_vcf_genotype_frequencies(vcf_file: str) -> pd.Series:
    """
    Calculates genotype frequencies from a VCF file.

    Parameters:
        - vcf_file (str) Path to the VCF file.

    Returns:
        - pd.Series A pandas Series representing the genotype frequencies.
    """
    vcf_data = pd.read_csv(vcf_file, sep='\t', comment='#', header=None)
    vcf_data.columns = ['CHROM', 'POS', 'ID', 'REF', 'ALT', 'QUAL', 'FILTER', 'INFO', 'FORMAT'] + [f'Sample_{i+1}' for i in range(len(vcf_data.columns) - 9)]
    genotypes = vcf_data.iloc[:, 9:]
    genotype_counts = genotypes.apply(pd.Series.value_counts).sum(axis=1)
    genotype_frequencies = genotype_counts / genotype_counts.sum()
    return genotype_frequencies

def compare_genotype_diversity(original_vcf: str, synthetic_vcf: str) -> None:
    """
    Analyzes and visualizes genotype diversity from original and synthetic VCF files.

    Parameters:
        - original_vcf (str)  Path to the original VCF file.
        - synthetic_vcf (str)  Path to the synthetic VCF file.

    Returns:
        - None: Displays a Plotly figure.
    """

    # Calculate genotype frequencies
    frequencies_original = calculate_vcf_genotype_frequencies(original_vcf)
    frequencies_synthetic = calculate_vcf_genotype_frequencies(synthetic_vcf)

    # Create subplots
    fig = sp.make_subplots(rows=1, cols=2, specs=[[{"type": "pie"}, {"type": "pie"}]], subplot_titles=['Genotype Diversity in Original VCF', 'Genotype Diversity in Synthetic VCF'])

    # Add plots to subplots
    fig.add_pie(labels=frequencies_original.index, values=frequencies_original.values, row=1, col=1)
    fig.add_pie(labels=frequencies_synthetic.index, values=frequencies_synthetic.values, row=1, col=2)

    # Update layout
    fig.update_layout(height=400, width=800)

    # Show the plot
    fig.show()

# ----------------
# Changed this function to the version below to handle the case where the number of synthic samples is different from the number of samples in the original genotype matrix
# def generate_synthetic_genotypes_freq(frequencies: list, n_samples: int) -> np.ndarray:
#     """
#     Generates synthetic genotypes based on genotype frequencies.

#     Parameters:
#         - frequencies (list of dict) : A list of dictionaries representing the frequency of each genotype for each variant.
#         - n_samples (int) : The number of synthetic samples to generate.

#     Returns:
#         - np.ndarray: A 2D NumPy array representing the synthetic genotype matrix, where rows correspond to samples and columns correspond to variants.
#     """
#     synthetic_genotypes = []
#     for freq_dict in frequencies:
#         genotypes = list(freq_dict.keys())
#         probabilities = list(freq_dict.values())
#         synthetic_genotypes.append(np.random.choice(genotypes, n_samples, p=probabilities))
#     return np.array(synthetic_genotypes).T

# def swap_genotypes(genotype_matrix: np.ndarray) -> np.ndarray:
#     """
#     Swaps the genotypes of the existing samples.

#     Parameters:
#         - genotype_matrix (np.ndarray) A 2D NumPy array representing the genotype matrix.

#     Returns:
#         - np.ndarray: A 2D NumPy array representing the swapped genotype matrix.
#     """
#     swapped_genotype_matrix = genotype_matrix.copy()
#     np.random.shuffle(swapped_genotype_matrix.T)
#     return swapped_genotype_matrix
# ----------------

def generate_synthetic_genotypes_freq(frequencies: list, n_samples: int) -> np.ndarray:
    """Generates synthetic genotypes based on genotype frequencies.

    Args:
        frequencies: A list of dictionaries, where each dictionary represents the
                   genotype frequencies for a single variant.  Keys are genotypes
                   (e.g., "0/0", "0/1", "1/1"), and values are their frequencies.
        n_samples: The desired number of synthetic samples.

    Returns:
        A NumPy array of shape (n_samples, n_variants) containing the synthetic genotypes.
    """
    n_variants = len(frequencies)  # Number of variants (columns)
    synthetic_genotypes = np.zeros((n_samples, n_variants), dtype=object)  # Important: Initialize with correct shape

    for i, freq_dict in enumerate(frequencies):  # Iterate through variants
        genotypes = list(freq_dict.keys())
        probabilities = list(freq_dict.values())
        synthetic_genotypes[:, i] = np.random.choice(genotypes, size=n_samples, p=probabilities) # Generate n_samples for each variant
    return synthetic_genotypes

def swap_genotypes(genotype_matrix: np.ndarray, n_samples: int, shuffling_rate: float = 1.0) -> np.ndarray:
    """
    Generates synthetic samples, controlling the proportion of samples 
    created by full genotype shuffling versus direct copying.

    Args:
        genotype_matrix (np.ndarray): The original encoded genotype matrix (samples x variants).
        n_samples (int): The total number of synthetic samples to generate.
        shuffling_rate (float): The proportion (0.0 to 1.0) of the 'n_samples' that will be 
                        created by **fully shuffling** the existing genotypes.
                        The remaining proportion (1 - shuffling_rate) will be created as 
                        **direct copies** of a randomly selected base sample.

    Returns:
        A NumPy array of shape (n_samples, n_variants) containing the synthetic encoded genotypes.
    """

    n_original_samples = genotype_matrix.shape[0]
    n_variants = genotype_matrix.shape[1]
    synthetic_genotypes = np.zeros((n_samples, n_variants), dtype=genotype_matrix.dtype)

    if not 0.0 <= shuffling_rate <= 1.0:
        raise ValueError("Parameter shuffling_rate must be between 0.0 and 1.0.")
    if n_original_samples == 0:
        return synthetic_genotypes
    
    # Calculate how many samples will be fully shuffled
    n_full_shuffle = int(np.round(n_samples * shuffling_rate))
    n_base_copy = n_samples - n_full_shuffle

    # --- 1. Full Shuffle Samples ---
    if n_full_shuffle > 0:
        # Pre-calculate random indices for the full shuffle group (n_full_shuffle x n_variants)
        random_indices = np.random.choice(
            n_original_samples, 
            size=(n_full_shuffle, n_variants), 
            replace=True
        )
        
        # Apply the full shuffle logic for the first n_full_shuffle samples
        for i in range(n_full_shuffle):
            synthetic_genotypes[i, :] = genotype_matrix[random_indices[i, :], range(n_variants)]

    # --- 2. Base Copy Samples ---
    if n_base_copy > 0:
        start_index = n_full_shuffle
        end_index = n_samples
        
        # Randomly choose n_base_copy original samples to serve as base copies (with replacement)
        base_sample_indices = np.random.choice(
            n_original_samples, 
            size=n_base_copy, 
            replace=True
        )
        
        # Copy the genotypes directly (0% swapping)
        synthetic_genotypes[start_index:end_index, :] = genotype_matrix[base_sample_indices, :]

    return synthetic_genotypes

def hybrid_genotype_swap(genotype_matrix: np.ndarray, frequencies: list, swap_fraction: float = 0.5) -> np.ndarray:
    """
    Swaps the genotypes of the existing samples with some randomness based on genotype frequencies.

    Parameters:
        - genotype_matrix (np.ndarray) A 2D NumPy array representing the genotype matrix.
        - frequencies (list of dict) A list of dictionaries representing the frequency of each genotype for each variant.
        - swap_fraction (float) The fraction of genotypes to swap randomly based on frequencies.

    Returns:
        - np.ndarray: A 2D NumPy array representing the hybrid swapped genotype matrix.
    """
    swapped_genotype_matrix = genotype_matrix.copy()
    n_samples, n_variants = genotype_matrix.shape
    n_swaps = int(n_samples * swap_fraction)

    for i in range(n_variants) :
        genotypes = list(frequencies[i].keys())
        probabilities = list(frequencies[i].values())
        swap_indices = np.random.choice(n_samples, n_swaps, replace=False)
        swapped_genotype_matrix[swap_indices, i] = np.random.choice(genotypes, n_swaps, p=probabilities)

    return swapped_genotype_matrix

class Critic(nn.Module):
    
    def __init__(self, n_variants):
        super(Critic, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(n_variants, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    
    def forward(self, x):
        return self.model(x)

def wasserstein_loss(y_true, y_pred):
    return torch.mean(y_true * y_pred)

def compute_gradient_penalty(critic, real_samples, fake_samples):
    # MODIFICATION 1: Create alpha tensor directly on the DEVICE
    alpha = torch.rand(real_samples.size(0), 1, device=DEVICE)

    alpha = alpha.expand(real_samples.size())
    interpolates = alpha * real_samples + ((1 - alpha) * fake_samples)
    interpolates = interpolates.requires_grad_(True)

    d_interpolates = critic(interpolates)

    # MODIFICATION 2: Create fake tensor (for grad_outputs) directly on the DEVICE
    fake = torch.ones(real_samples.size(0), 1, device=DEVICE)

    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake, # Uses the GPU tensor
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

def train_wgan_gp(generator, critic, genotype_matrix, latent_dim, epochs=100, batch_size=64, lr_g=0.0002, lr_d=0.00005, lambda_gp=10):
    optimizer_g = optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.9))
    optimizer_d = optim.Adam(critic.parameters(), lr=lr_d, betas=(0.5, 0.9))

    loss_dict = {}
    # MODIFICATION 1: Initialize loss tensors on the DEVICE
    g_loss = torch.tensor(0.0, device=DEVICE)
    d_loss = torch.tensor(0.0, device=DEVICE)
    
    # MODIFICATION 2: Add print statement for debugging
    print(f"Starting WGAN-GP training on device: {DEVICE}") 
    
    for epoch in range(epochs):
        for _ in range(5):  # Train critic more frequently
            # Train critic
            optimizer_d.zero_grad()
            idx = np.random.randint(0, genotype_matrix.shape[0], batch_size)
            # MODIFICATION 3: Move real_genotypes to DEVICE
            real_genotypes = torch.tensor(genotype_matrix[idx], dtype=torch.float32, device=DEVICE)

            # MODIFICATION 4: Move noise to DEVICE
            noise = torch.randn(batch_size, latent_dim, device=DEVICE)

            fake_genotypes = generator(noise)

            real_validity = critic(real_genotypes)
            fake_validity = critic(fake_genotypes.detach())
            gradient_penalty = compute_gradient_penalty(critic, real_genotypes, fake_genotypes)
            d_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + lambda_gp * gradient_penalty

            d_loss.backward()
            optimizer_d.step()

        # Train generator
        optimizer_g.zero_grad()
        # MODIFICATION 5: Move noise to DEVICE
        noise = torch.randn(batch_size, latent_dim, device=DEVICE)

        fake_genotypes = generator(noise)
        g_loss = -torch.mean(critic(fake_genotypes))

        g_loss.backward()
        optimizer_g.step()

        if epoch % 1000 == 0:
            loss_dict[epoch] = {'D_loss': d_loss.item(), 'G_loss': g_loss.item()}
            # print(f"{epoch} [D loss: {d_loss.item()}] [G loss: {g_loss.item()}]")

    return loss_dict

# ----------------- CGAN -------------------
class Categorical_Generator(nn.Module):
    def __init__(self, latent_dim, n_variants, n_categories):
        super(Categorical_Generator, self).__init__()
        self.n_variants = n_variants
        self.n_categories = n_categories
        
        self.main = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            # Output K logits for each of the N_variants
            nn.Linear(512, n_variants * n_categories) 
        )

    def forward(self, z, temperature=1.0):
        # 1. Output logits
        logits = self.main(z)
        # 2. Reshape to (Batch_size, N_variants, N_categories)
        logits = logits.view(-1, self.n_variants, self.n_categories)
        
        # 3. Apply Gumbel-Softmax to get soft, differentiable one-hot vectors
        # F.gumbel_softmax samples from the distribution
        soft_one_hot = F.gumbel_softmax(logits, tau=temperature, hard=False, dim=-1)
        
        # Output is (Batch_size, N_variants, N_categories)
        return soft_one_hot

class Categorical_Discriminator(nn.Module):
    def __init__(self, n_variants, n_categories):
        super(Categorical_Discriminator, self).__init__()
        # Input size is N_variants * N_categories (flattened one-hot vectors)
        input_dim = n_variants * n_categories
        
        self.main = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid() # Use Sigmoid for standard GAN
        )

    def forward(self, x):
        # Flatten the input from (Batch, N_variants, N_categories) to (Batch, input_dim)
        x = x.view(x.size(0), -1)
        return self.main(x)


def one_hot_encode_genotypes(encoded_matrix: np.ndarray) -> tuple:
    """
    Converts the complex integer matrix into a one-hot encoded matrix and 
    provides the mapping for categories.
    """
    unique_categories = np.unique(encoded_matrix)
    category_map = {val: i for i, val in enumerate(unique_categories)}
    K = len(unique_categories)
    
    N_samples, N_variants = encoded_matrix.shape
    one_hot_matrix = np.zeros((N_samples, N_variants, K), dtype=np.float32)

    for i, category_val in enumerate(unique_categories):
        # Set the corresponding index to 1.0 for each category
        one_hot_matrix[:, :, i] = (encoded_matrix == category_val)

    return one_hot_matrix, category_map, K

def decode_one_hot_to_integers(one_hot_tensor: torch.Tensor, category_map: dict) -> np.ndarray:
    """
    Decodes a tensor of one-hot genotype vectors back into the original complex 
    integer encoding.

    Parameters:
        - one_hot_tensor (torch.Tensor): A tensor of shape (N_samples, N_variants, K) 
                                         containing hard one-hot vectors.
        - category_map (dict): The mapping dictionary {original_integer_code: one_hot_index}.

    Returns:
        - np.ndarray: A 2D NumPy array of shape (N_samples, N_variants) 
                      containing the original genotype integer codes.
    """
    
    # Move tensor to CPU and convert to numpy
    one_hot_matrix = one_hot_tensor.cpu().numpy()
    
    N_samples, N_variants, K = one_hot_matrix.shape
    
    # 1. Find the index of the '1' in each one-hot vector (the decoded category index)
    # argmax finds the index of the largest value, which is 1.0 in a hard one-hot vector
    category_indices = np.argmax(one_hot_matrix, axis=2) 
    
    # 2. Reverse the category map to map index -> original code
    reverse_map = {index: code for code, index in category_map.items()}
    
    # 3. Map the indices back to the original integer codes
    decoded_matrix = np.vectorize(reverse_map.get)(category_indices)
    
    return decoded_matrix.astype(int)

def train_cgan_gumbel(generator, discriminator, one_hot_matrix, latent_dim, K, 
                      epochs=10000, batch_size=64, lr_g=0.0002, lr_d=0.0001, 
                      temperature_start=1.0, temperature_end=0.1, annealing_steps=5000):
    
    criterion = nn.BCEWithLogitsLoss() # Numerically stable for the final Sigmoid-less output
    optimizer_g = optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.9))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.9))

    loss_dict = {}
    
    # Prepare DataLoader
    data = torch.tensor(one_hot_matrix, dtype=torch.float32)
    dataset = TensorDataset(data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Label setup
    real_labels = torch.ones(batch_size, 1, device=DEVICE) * 0.9  # Label smoothing
    fake_labels = torch.zeros(batch_size, 1, device=DEVICE)
    
    # Calculate annealing schedule for temperature
    def get_temperature(step):
        # Linear annealing from temp_start down to temp_end over annealing_steps
        if step < annealing_steps:
            return temperature_start * (1.0 - step / annealing_steps) + temperature_end * (step / annealing_steps)
        else:
            return temperature_end

    global_step = 0
    
    for epoch in range(epochs):
        for real_data_batch in dataloader:
            real_genotypes = real_data_batch[0].to(DEVICE)
            # Determine the actual batch size for this iteration
            current_batch_size = real_genotypes.size(0)

            # Re-create label tensors dynamically inside the loop
            # This ensures the target size matches the current batch size
            real_labels = torch.ones(current_batch_size, 1, device=DEVICE) * 0.9  # Label smoothing
            fake_labels = torch.zeros(current_batch_size, 1, device=DEVICE)

            # --- 1. Train Discriminator ---
            optimizer_d.zero_grad()
            
            # Real data loss
            d_real_loss = criterion(discriminator(real_genotypes), real_labels)
            
            # Fake data loss
            noise = torch.randn(current_batch_size, latent_dim, device=DEVICE)
            tau = get_temperature(global_step)
            
            # Generator outputs soft one-hot vectors using current temperature (tau)
            fake_genotypes = generator(noise, temperature=tau)
            
            # Detach G from the graph for D training
            d_fake_loss = criterion(discriminator(fake_genotypes.detach()), fake_labels)
            
            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            optimizer_d.step()
            
            # --- 2. Train Generator (Typically 1:1 ratio for CGANs, but can be adjusted) ---
            optimizer_g.zero_grad()
            
            # Generate new fake data
            noise = torch.randn(current_batch_size, latent_dim, device=DEVICE)
            tau = get_temperature(global_step)
            fake_genotypes = generator(noise, temperature=tau)
            
            # Generator wants to maximize D's output (label: 1)
            g_loss = criterion(discriminator(fake_genotypes), real_labels)
            
            g_loss.backward()
            optimizer_g.step()
            
            global_step += 1

        if epoch % 1000 == 0:
            loss_dict[epoch] = {'D_loss': d_loss.item(), 'G_loss': g_loss.item(), 'Temp': tau} # type: ignore
            # print(f"Epoch {epoch} [D loss: {d_loss.item()}] [G loss: {g_loss.item()}] [Temp: {tau:.4f}]")
            
    return loss_dict

def generate_synthetic_genotypes_cgan(generator, latent_dim, n_synthetic_samples, K, temperature=0.1):
    """
    Generates synthetic genotypes using the trained Categorical Generator.
    
    This function uses a low temperature (tau) and hard=True to sample discrete, 
    non-differentiable one-hot vectors from the Gumbel-Softmax distribution.

    Parameters:
        - generator (nn.Module): The trained Categorical_Generator.
        - latent_dim (int): The dimension of the input noise vector.
        - n_synthetic_samples (int): The number of synthetic samples to generate.
        - K (int): The number of genotype categories (size of the one-hot vector).
        - temperature (float): A low temperature for "hard" sampling (e.g., 0.1).

    Returns:
        - torch.Tensor: A tensor of shape (n_synthetic_samples, N_variants, K)
                        containing hard (discrete) one-hot vectors.
    """
    generator.eval()
    
    with torch.no_grad():
        # 1. Create noise vector
        noise = torch.randn(n_synthetic_samples, latent_dim, device=DEVICE)
        
        # 2. Get logits from the generator
        logits = generator.main(noise)
        logits = logits.view(-1, generator.n_variants, K)
        
        # 3. Apply Gumbel-Softmax with hard=True to get discrete one-hot vectors
        # NOTE: We use F.gumbel_softmax directly here, as generator.forward() has a hard=False default.
        # This is a common pattern when defining Gumbel-Softmax within a forward pass.
        hard_one_hot = F.gumbel_softmax(logits, tau=temperature, hard=True, dim=-1)
        
    generator.train()
    return hard_one_hot

# ----------------- CGAN End ---------------

# ----------------------------
class DiffusionModel(nn.Module):
    def __init__(self, n_variants, n_steps=1000):
        super(DiffusionModel, self).__init__()
        self.n_variants = n_variants
        self.n_steps = n_steps
        self.model = nn.Sequential(
            nn.Linear(n_variants, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_variants)
        )

    def forward(self, x, t):
        return self.model(x)

def q_sample(x_start, t, noise):
    return x_start * (1 - t) + noise * t

def p_sample(model, x, t):
    return model(x, t)

def normalize_genotypes(genotype_matrix):
    max_val = np.max(genotype_matrix)
    min_val = np.min(genotype_matrix)
    return (genotype_matrix - min_val) / (max_val - min_val), min_val, max_val

def denormalize_genotypes(normalized_matrix, min_val, max_val):
    return normalized_matrix * (max_val - min_val) + min_val

def train_diffusion(model, genotype_matrix, n_steps=1000, epochs=10000, batch_size=64, lr=0.0002):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    normalized_genotype_matrix, min_val, max_val = normalize_genotypes(genotype_matrix)

    for epoch in range(epochs):
        idx = np.random.randint(0, normalized_genotype_matrix.shape[0], batch_size)
        real_genotypes = torch.tensor(normalized_genotype_matrix[idx], dtype=torch.float32)
        noise = torch.randn_like(real_genotypes)
        t = torch.rand(batch_size, 1)

        x_t = q_sample(real_genotypes, t, noise)
        x_0_pred = p_sample(model, x_t, t)

        loss = criterion(x_0_pred, real_genotypes)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 1000 == 0:
            print(f"{epoch} [Loss: {loss.item()}]")

# ----------------------------
def generate_synthetic_genotypes(model, n_samples, n_variants, n_steps=1000, min_val=-1, max_val=99, valid_genotypes=None):
    noise = torch.randn(n_samples, n_variants)
    t = torch.linspace(1, 0, n_steps).unsqueeze(1)
    x_t = noise

    for i in range(n_steps):
        x_t = p_sample(model, x_t, t[i])

    synthetic_genotypes = x_t.detach().numpy()
    synthetic_genotypes = denormalize_genotypes(synthetic_genotypes, min_val, max_val)
    synthetic_genotypes = np.round(synthetic_genotypes).astype(int)

    # Handle NaN values
    synthetic_genotypes = np.nan_to_num(synthetic_genotypes, nan=-1)

    # Ensure values are within a valid range
    synthetic_genotypes = np.clip(synthetic_genotypes, -1, 99)

    # Filter out invalid genotypes
    if valid_genotypes is not None:
        synthetic_genotypes = np.where(np.isin(synthetic_genotypes, valid_genotypes), synthetic_genotypes, -1)

    return synthetic_genotypes

class SyntheticVCFGenerator:
    def __init__(self, input_vcf_path, n_synthetic_samples=100, latent_dim=100, shuffling_rate=1.0):
        """
        Initializes the VCF Generator with data and configuration.

        Args:
            input_vcf_path (str): Path to the original VCF file.
            n_synthetic_samples (int): Number of synthetic samples to generate.
            latent_dim (int): Latent dimension for GAN/WGAN methods.
            shuffling_rate (float): Proportion (0.0 to 1.0) of synthetic samples that are fully shuffled.
        """
        self.header, self.samples, self.variants = read_vcf(input_vcf_path)
        self.genotype_matrix = extract_genotype_matrix(self.variants)
        self.n_synthetic_samples = n_synthetic_samples
        self.shuffling_rate = shuffling_rate
        self.latent_dim = latent_dim
        self.shuffling_rate = shuffling_rate
        self.generated_vcf_path = None
        self.loss_dict = None
        
        # New: Track model wrappers for easier MIA scoring later
        self.model_instances = {} 

        self.synthetic_sample_ids = [f'syn_{i+1}' for i in range(self.n_synthetic_samples)]
        self._update_vcf_header()

    def _update_vcf_header(self):
        """
        Generates synthetic sample IDs and updates the VCF header in place 
        to reflect the new sample count.
        """
        header_sample_line_index = next(
            i for i, line in enumerate(self.header) if line.startswith('#CHROM')
        )
        original_sample_line_parts = self.header[header_sample_line_index].strip().split('\t')
        
        new_sample_line = '\t'.join(
            original_sample_line_parts[:9] + self.synthetic_sample_ids
        ) + '\n'
        
        self.header[header_sample_line_index] = new_sample_line
    
    def generate(self, method, output_vcf_path, shuffling_rate=None):
        current_rate = shuffling_rate if shuffling_rate is not None else self.shuffling_rate
        # Ensure genotype_matrix is a 2D NumPy array before doing anything
        if not isinstance(self.genotype_matrix, np.ndarray):
            self.genotype_matrix = np.array(self.genotype_matrix)
    
        if method == 'frequency':
            self.generated_vcf_path = self._generate_frequency(output_vcf_path)
        elif method == 'shuffle':
            self.generated_vcf_path = self._generate_shuffle(output_vcf_path, current_rate)
        elif method == 'hybrid':
            self.generated_vcf_path = self._generate_hybrid(output_vcf_path)
        elif method == 'gan':
            self.generated_vcf_path, self.loss_dict = self._generate_gan(output_vcf_path)
        elif method == 'cgan':
            self.generated_vcf_path, self.loss_dict = self._generate_cgan(output_vcf_path)
        elif method == 'wgan':
            self.generated_vcf_path, self.loss_dict = self._generate_wgan(output_vcf_path)
        else:
            raise ValueError(f"Invalid method: {method}")

        return self.generated_vcf_path  # Return the path (or None if an error occurred)

    def _generate_frequency(self, output_vcf_path):
        frequencies = calculate_genotype_frequencies(self.genotype_matrix)
        synthetic_genotypes = generate_synthetic_genotypes_freq(frequencies, self.n_synthetic_samples)
        encoded = False
        output_vcf_path = write_vcf(output_vcf_path, self.header, self.samples, self.variants, synthetic_genotypes, encoded=encoded)
        return output_vcf_path

    def _generate_shuffle(self, output_vcf_path, rate):
        synthetic_genotypes = swap_genotypes(self.genotype_matrix, self.n_synthetic_samples, shuffling_rate=rate)
        encoded = False
        output_vcf_path = write_vcf(output_vcf_path, self.header, self.samples, self.variants, synthetic_genotypes, encoded=encoded)
        return output_vcf_path

    def _generate_hybrid(self, output_vcf_path):
        frequencies = calculate_genotype_frequencies(self.genotype_matrix)
        synthetic_genotypes = hybrid_genotype_swap(self.genotype_matrix, frequencies)
        encoded = False
        output_vcf_path = write_vcf(output_vcf_path, self.header, self.samples, self.variants, synthetic_genotypes, encoded=encoded)
        return output_vcf_path
    
    def _generate_gan(self, output_vcf_path):
        encoded_genotype_matrix = encode_genotypes(self.genotype_matrix)
        generator = Generator(self.latent_dim, encoded_genotype_matrix.shape[1]).to(DEVICE)
        discriminator = Discriminator(encoded_genotype_matrix.shape[1]).to(DEVICE)
        loss_dict = train_gan_balanced(generator, discriminator, encoded_genotype_matrix, self.latent_dim)
        synthetic_genotypes = generate_synthetic_genotypes_gan(generator, self.latent_dim, self.n_synthetic_samples)
        encoded = True
        output_vcf_path = write_vcf(output_vcf_path, self.header, self.samples, self.variants, synthetic_genotypes, encoded=encoded)
        return output_vcf_path, loss_dict

    def _generate_wgan(self, output_vcf_path):
        encoded_genotype_matrix = encode_genotypes(self.genotype_matrix)
        generator = Generator(self.latent_dim, encoded_genotype_matrix.shape[1]).to(DEVICE)
        critic = Critic(encoded_genotype_matrix.shape[1]).to(DEVICE)
        loss_dict = train_wgan_gp(generator, critic, encoded_genotype_matrix, self.latent_dim)
        synthetic_genotypes = generate_synthetic_genotypes_gan(generator, self.latent_dim, self.n_synthetic_samples)
        encoded = True
        output_vcf_path = write_vcf(output_vcf_path, self.header, self.samples, self.variants, synthetic_genotypes, encoded=encoded)
        return output_vcf_path, loss_dict

    def _generate_cgan(self, output_vcf_path):
        # 1. Get complex integer encoding
        encoded_genotype_matrix = encode_genotypes(self.genotype_matrix)
        
        # 2. Convert to One-Hot Format and identify categories (CRUCIAL STEP)
        one_hot_matrix, category_map, K = one_hot_encode_genotypes(encoded_genotype_matrix)
        
        N_variants = encoded_genotype_matrix.shape[1] # Number of variants/SNPs
        
        # Instantiate the new categorical networks
        generator = Categorical_Generator(self.latent_dim, N_variants, K).to(DEVICE)
        discriminator = Categorical_Discriminator(N_variants, K).to(DEVICE)
        
        # Train the CGAN
        loss_dict = train_cgan_gumbel(generator, discriminator, one_hot_matrix, self.latent_dim, K)
        
        # Generate synthetic samples using 'hard' Gumbel-Softmax (discrete output)
        synthetic_one_hot = generate_synthetic_genotypes_cgan(generator, self.latent_dim, self.n_synthetic_samples, K)

        # Decode the one-hot output back to the original integer codes
        synthetic_genotypes = decode_one_hot_to_integers(synthetic_one_hot, category_map)
        
        # Write VCF (assuming write_vcf can handle this final integer format)
        encoded = True
        output_vcf_path = write_vcf(output_vcf_path, self.header, self.samples, self.variants, synthetic_genotypes, encoded=encoded)
        return output_vcf_path, loss_dict


def plot_loss(loss_dict, title):
    data = []
    for epoch, losses in loss_dict.items():
        data.append({'epoch': epoch, 'D_loss': losses['D_loss'], 'G_loss': losses['G_loss']})

    df = pd.DataFrame(data)

    fig = px.line(df, x='epoch', y=['D_loss', 'G_loss'], title=f'{title} Training Losses', 
                  labels={'value': 'Loss', 'variable': 'Loss Type'}, markers=True)
    fig.show()

def train_gan_with_grid_search(genotype_matrix, latent_dim, weights_tensor, epochs=10000, batch_size=64):

    best_g_loss = float('inf')  # Initialize with infinity
    best_d_loss = float('inf')  # Initialize with infinity
    best_lr_g = None
    best_lr_d = None
    best_generator = None
    best_discriminator = None

    # Define the learning rate grid
    lr_g_values = [0.0001, 0.0002, 0.0005, 0.001]  # Example values
    lr_d_values = [0.00001, 0.00002, 0.00005, 0.0001]  # Example values

    for lr_g, lr_d in itertools.product(lr_g_values, lr_d_values):
        print(f"Trying lr_g: {lr_g}, lr_d: {lr_d}")

        generator = Generator(latent_dim, genotype_matrix.shape[1])  # Re-initialize for each trial
        discriminator = Discriminator(genotype_matrix.shape[1])  # Re-initialize
        criterion = nn.BCELoss()
        optimizer_g = optim.Adam(generator.parameters(), lr=lr_g)
        optimizer_d = optim.Adam(discriminator.parameters(), lr=lr_d)

        loss_dict = {}  # Store losses for this combination
        g_loss = torch.tensor(0.0)
        d_loss = torch.tensor(0.0)
        for epoch in range(epochs):
            # Train generator
            for _ in range(2):  # Train generator more frequently
                optimizer_g.zero_grad()
                noise = torch.randn(batch_size, latent_dim)
                fake_genotypes = generator(noise)
                g_loss = criterion(discriminator(fake_genotypes), torch.ones(batch_size, 1) * 0.9)  # Label smoothing
                g_loss.backward()
                optimizer_g.step()

            # Train discriminator (using the *same* weights calculation as train_gan_balanced)
            idx = np.random.randint(0, genotype_matrix.shape[0], batch_size)
            real_genotypes = torch.tensor(genotype_matrix[idx], dtype=torch.float32)

            real_weights = weights_tensor[idx]  # Use the pre-calculated tensor

            noise = torch.randn(batch_size, latent_dim)
            fake_genotypes = generator(noise)

            optimizer_d.zero_grad()
            # real_loss = criterion(discriminator(real_genotypes + 0.05 * torch.randn_like(real_genotypes)),
            #                      torch.ones(batch_size, 1) * 0.9) * real_weights.mean() # Add noise and label smoothing and weights
            real_loss = criterion(discriminator(real_genotypes + 0.05 * torch.randn_like(real_genotypes)), torch.ones(batch_size, 1) * 0.9) * real_weights.view(-1, 1)  # Element-wise multiplication, reshape real_weights
            real_loss = real_loss.mean()  # Average the weighted losses

            fake_loss = criterion(discriminator(fake_genotypes.detach() + 0.05 * torch.randn_like(fake_genotypes)),
                                 torch.zeros(batch_size, 1))
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_d.step()

            if epoch % 1000 == 0:
                loss_dict[epoch] = {'D_loss': d_loss.item(), 'G_loss': g_loss.item()}

                # Basic early stopping
                if epoch > 5000:  # Check only after a few epochs
                    losses = list(loss_dict.values())  # Get the list of dictionaries
                    g_losses = [loss['G_loss'] for loss in losses[-5:]]  # Extract G_loss values
                    avg_g_loss_recent = np.mean(g_losses)

                    if avg_g_loss_recent > best_g_loss:
                        print("<<< Early stopping triggered")
                        break

        # Evaluate
        losses = list(loss_dict.values())  # Get the list of dictionaries
        g_losses = [loss['G_loss'] for loss in losses[-10:]]  # Extract G_loss values
        d_losses = [loss['D_loss'] for loss in losses[-10:]]  # Extract D_loss values
        avg_g_loss = np.mean(g_losses)
        avg_d_loss = np.mean(d_losses)

        if avg_g_loss < best_g_loss:
            best_g_loss = avg_g_loss
            best_d_loss = avg_d_loss
            best_lr_g = lr_g
            best_lr_d = lr_d
            best_generator = generator
            best_discriminator = discriminator

        print(f"lr_g: {lr_g}, lr_d: {lr_d}, Avg G Loss: {avg_g_loss:.2f}, Avg D Loss: {avg_d_loss:.2f}")

    print(f"Best lr_g: {best_lr_g}, Best lr_d: {best_lr_d}, Best Avg G Loss: {best_g_loss}, Best Avg D Loss: {best_d_loss}")
    return best_generator, best_discriminator, best_lr_g, best_lr_d


class GeneratorMLP(nn.Module):
    def __init__(self, latent_dim, n_variants):
        super().__init__() 
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256),  # Increased neurons
            nn.LeakyReLU(0.2),         # LeakyReLU instead of ReLU
            nn.BatchNorm1d(256),       # Batch Normalization
            nn.Linear(256, 512),      # Increased neurons
            nn.LeakyReLU(0.2),         # LeakyReLU
            nn.BatchNorm1d(512),       # Batch Normalization
            nn.Linear(512, 1024),      # Increased neurons
            nn.LeakyReLU(0.2),         # LeakyReLU
            nn.BatchNorm1d(1024),       # Batch Normalization
            nn.Linear(1024, n_variants),
            nn.Tanh()
        )

    def forward(self, z):
        return self.model(z)

class DiscriminatorMLP(nn.Module):
    def __init__(self, n_variants):
        super().__init__() 
        self.model = nn.Sequential(
            nn.Linear(n_variants, 1024),   # Increased neurons
            nn.LeakyReLU(0.2),          # LeakyReLU
            nn.Dropout(0.3),            # Dropout for regularization
            nn.Linear(1024, 512),       # Increased neurons
            nn.LeakyReLU(0.2),          # LeakyReLU
            nn.Dropout(0.3),            # Dropout
            nn.Linear(512, 256),       # Increased neurons
            nn.LeakyReLU(0.2),          # LeakyReLU
            nn.Dropout(0.3),            # Dropout
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

class Generator1DConv(nn.Module):
    def __init__(self, latent_dim, n_variants):
        super().__init__() 
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256 * 4),  # Initial linear layer to reshape input
            nn.LeakyReLU(0.2),
            nn.Unflatten(1, (256, 4)),       # Reshape to (batch_size, 256, 4) for Conv1d
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1),  # ConvTranspose1d
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(128),
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),   # ConvTranspose1d
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(64),
            nn.ConvTranspose1d(64, 1, kernel_size=4, stride=2, padding=1),      # ConvTranspose1d
            nn.Tanh()  # Output is now (batch_size, 1, n_variants)
        )
        self.output_linear = nn.Linear(4 * 4 * 4, n_variants)  # Linear layer to adjust output size

    def forward(self, z):
        x = self.model(z)
        x = x.view(x.size(0), -1) # Flatten the output of the convolutional layers
        x = self.output_linear(x) # Apply the linear layer to get the correct output size
        return x

class Discriminator1DConv(nn.Module):
    def __init__(self, n_variants):
        super().__init__() 
        self.model = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=4, stride=2, padding=1),  # Conv1d
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),  # Conv1d
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Conv1d(128, 256, kernel_size=4, stride=2, padding=1),  # Conv1d
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
        )
        self.fc = nn.Sequential( # Fully connected layers for the final output
            nn.Linear(256 * 4, 1),  # Linear layer after conv layers
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(x.size(0), 1, x.size(1)) # Reshape to (batch_size, 1, n_variants)
        x = self.model(x)
        x = x.view(x.size(0), -1)  # Flatten the output of the convolutional layers
        x = self.fc(x)
        return x

def train_gan_with_full_grid_search(genotype_matrix, latent_dim, weights_tensor, epochs=10000):
    best_g_loss = float('inf')
    best_d_loss = float('inf')
    best_lr_g = None
    best_lr_d = None
    best_batch_size = None
    best_max_norm = None
    best_generator = None
    best_discriminator = None

    lr_g_values = [0.0001, 0.0002, 0.0005, 0.001, 0.002]
    lr_d_values = [0.000001, 0.00001, 0.00002, 0.00005]
    batch_size_values = [8, 16, 32, 64]
    max_norm_values = [0.1, 0.5, 1.0, 2.0, 5.0]
    generator_types = ["MLP", "1DConv"] # List of generator types


    # for lr_g, lr_d, batch_size, max_norm in itertools.product(lr_g_values, lr_d_values, batch_size_values, max_norm_values):
    #     print(f"Trying lr_g: {lr_g}, lr_d: {lr_d}, batch_size: {batch_size}, max_norm: {max_norm}")

    #     generator = Generator(latent_dim, genotype_matrix.shape[1])
    #     discriminator = Discriminator(genotype_matrix.shape[1])
    
    for lr_g, lr_d, batch_size, max_norm, generator_type in itertools.product(lr_g_values, lr_d_values, batch_size_values, max_norm_values, generator_types): # Added generator_type to the product
        print(f"Trying lr_g: {lr_g}, lr_d: {lr_d}, batch_size: {batch_size}, max_norm: {max_norm}, Generator: {generator_type}")

        # Instantiate the correct generator based on the type
        if generator_type == "MLP":
            generator = GeneratorMLP(latent_dim, genotype_matrix.shape[1])
            discriminator = DiscriminatorMLP(genotype_matrix.shape[1]) # Use MLP discriminator for MLP generator
        elif generator_type == "1DConv":
            generator = Generator1DConv(latent_dim, genotype_matrix.shape[1])
            discriminator = Discriminator1DConv(genotype_matrix.shape[1]) # Use 1DConv discriminator for 1DConv generator
        else:
            raise ValueError("Invalid generator type")
    
        criterion = nn.BCELoss()
        optimizer_g = optim.Adam(generator.parameters(), lr=lr_g)
        optimizer_d = optim.Adam(discriminator.parameters(), lr=lr_d)

        loss_dict = {}
        g_loss = torch.tensor(0.0)
        for epoch in range(epochs):
            # Train generator
            for _ in range(2):
                optimizer_g.zero_grad()
                noise = torch.randn(batch_size, latent_dim)
                fake_genotypes = generator(noise)
                g_loss = criterion(discriminator(fake_genotypes), torch.ones(batch_size, 1) * 0.9)
                g_loss.backward()
                optimizer_g.step()

            # Train discriminator
            idx = np.random.randint(0, genotype_matrix.shape[0], batch_size)
            real_genotypes = torch.tensor(genotype_matrix[idx], dtype=torch.float32)
            real_weights = weights_tensor[idx]
            noise = torch.randn(batch_size, latent_dim)
            fake_genotypes = generator(noise)

            optimizer_d.zero_grad()
            real_loss = criterion(discriminator(real_genotypes + 0.05 * torch.randn_like(real_genotypes)), torch.ones(batch_size, 1) * 0.9) * real_weights.view(-1, 1)
            real_loss = real_loss.mean()
            fake_loss = criterion(discriminator(fake_genotypes.detach() + 0.05 * torch.randn_like(fake_genotypes)), torch.zeros(batch_size, 1))
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()

            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=max_norm) # type: ignore

            optimizer_d.step()

            if epoch % 1000 == 0:
                loss_dict[epoch] = {'D_loss': d_loss.item(), 'G_loss': g_loss.item()}

                if epoch > 5000:
                    losses = list(loss_dict.values())
                    g_losses = [loss['G_loss'] for loss in losses[-5:]]
                    avg_g_loss_recent = np.mean(g_losses)

                    if avg_g_loss_recent > best_g_loss:
                        print("<<< Early stopping triggered")
                        break

        # Evaluate
        losses = list(loss_dict.values())
        g_losses = [loss['G_loss'] for loss in losses[-10:]]
        d_losses = [loss['D_loss'] for loss in losses[-10:]]
        avg_g_loss = np.mean(g_losses)
        avg_d_loss = np.mean(d_losses)

        if avg_g_loss < best_g_loss:
            best_g_loss = avg_g_loss
            best_d_loss = avg_d_loss
            best_lr_g = lr_g
            best_lr_d = lr_d
            best_batch_size = batch_size
            best_max_norm = max_norm
            best_generator = generator
            best_discriminator = discriminator

        print(f"lr_g: {lr_g}, lr_d: {lr_d}, batch_size: {batch_size}, max_norm: {max_norm}, Avg G Loss: {avg_g_loss:.2f}, Avg D Loss: {avg_d_loss:.2f}")

    print(f"Best lr_g: {best_lr_g}, Best lr_d: {best_lr_d}, Best batch_size: {best_batch_size}, Best max_norm: {best_max_norm}, Best Avg G Loss: {best_g_loss}, Best Avg D Loss: {best_d_loss}")
    return best_generator, best_discriminator, best_lr_g, best_lr_d, best_batch_size, best_max_norm

# ----------------------------
# Membership Inference Attack (MIA) Functions

def load_vcf_variants(filepath: str) -> list:
    """
    Loads and parses a VCF file, returning a list of all variant data rows.

    This function reads the VCF file specified by `filepath`, skips all header lines (starting with '#'), and splits each data line by the tab delimiter.

    Args:
        filepath (str): The full path to the VCF file.

    Returns:
        list: A list of lists, where each inner list represents a complete variant row (e.g., Chrom, Pos, ID, Ref, Alt, and all sample genotype fields).

    Raises:
        FileNotFoundError: If the specified VCF file does not exist.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"VCF file not found at path: {filepath}")
    variants = []
    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('#'): 
                continue
            variants.append(line.strip().split('\t'))
    return variants

## --- Configuration ---

## Hyperparameters for the MIATrain Attack Classifier (M_attack)
ATTACK_MODEL_PARAMS = {
    'epochs': 10,
    'batch_size': 32,
    'verbose': 0
}

## Algorithm parameters (as defined in the paper)
K_SHADOWS = 5           # k: number of shadow models/iterations
N_SYNTHETIC_TESTS = 5   # ns: number of synthetic test sets
SIZE_N = 50             # n: size of the reference dataset (subset of X_orig)
SIZE_M = 100            # m: size of the synthetic dataset for each sample

### Generative Model Wrapper
class GenerativeModelWrapper:
    """
    Adapter class for MIATrain/MIAGain. This class is instantiated and trained repeatedly 
    on different genotype matrices (R_i vs R'_i), capturing the effect of the target record.
    """
    def __init__(self, input_dim, method='wgan', latent_dim=100):
        self.input_dim = input_dim
        self.method = method
        self.latent_dim = latent_dim
        self.generator = None  # Stores the trained GAN/WGAN generator instance
        self.critic = None 
        self.raw_data = None   # Stores raw data for non-GAN methods (frequency, shuffle)

    def train(self, raw_genotype_matrix):
        """
        Trains the specific generative method on the provided raw genotype matrix (strings).
        """
        if self.method in ['gan', 'wgan']:
            # 1. ENCODING
            encoded_data = encode_genotypes(raw_genotype_matrix)
            # 2. TRAINING
            self.generator = Generator(self.latent_dim, encoded_data.shape[1]).to(DEVICE)
            
            if self.method == 'wgan':
                # Attach to self so it persists after training
                self.critic = Critic(encoded_data.shape[1]).to(DEVICE) 
                _ = train_wgan_gp(self.generator, self.critic, encoded_data, self.latent_dim)
            else: 
                self.critic = Discriminator(encoded_data.shape[1]).to(DEVICE)
                _ = train_gan_balanced(self.generator, self.critic, encoded_data, self.latent_dim)        
        
        elif self.method in ['frequency', 'shuffle', 'hybrid']:
            # For non-GANs, the 'training' simply stores the data set to calculate rules later
            self.raw_data = raw_genotype_matrix
        
        else:
            raise ValueError(f"Invalid generation method: {self.method}")

    def sample(self, num_samples):
        """
        Generates synthetic data (encoded format) using the trained model/rules.
        """
        if self.generator:
            # For GAN/WGAN
            self.generator.eval() # <--- Good practice for evaluation
            with torch.no_grad(): # <--- Saves memory during sampling
                return generate_synthetic_genotypes_gan(self.generator, self.latent_dim, num_samples)
        
        elif self.raw_data is not None:
            # For non-GANs (using stored raw_data)
            if self.method == 'frequency':
                synthetic_raw = generate_synthetic_genotypes_freq(
                    calculate_genotype_frequencies(self.raw_data), num_samples
                )
            elif self.method == 'shuffle':
                synthetic_raw = swap_genotypes(self.raw_data, num_samples)
            elif self.method == 'hybrid':
                synthetic_raw = hybrid_genotype_swap(
                    self.raw_data, calculate_genotype_frequencies(self.raw_data)
                )
            else:
                raise NotImplementedError(f"Sampling logic for method '{self.method}' not found.")

            # Return the encoded matrix for the Attack Classifier
            return encode_genotypes(synthetic_raw)
        
        else:
            raise RuntimeError("Model not trained or raw data not set before calling sample().")

### Algorithm 1 `MIATrain` Implementation
def build_attack_classifier(input_dim):
    """
    Constructs and compiles the Keras classifier (M_attack) used for the 
    Membership Inference Attack (MIA).

    This classifier is trained to distinguish between synthetic VCF data generated 
    by a GM trained with a target record (Label 1) versus without it (Label 0).
    The input dimension is the flattened size of the synthetic test set (m * variants).

    Args:
        input_dim (int): The required input dimension for the model, equal to the number of synthetic records per test set (m) multiplied by the number of variants.

    Returns:
        tf.keras.Model: A compiled TensorFlow/Keras sequential model ready for training. 
                        It uses binary cross-entropy loss and the Adam optimizer.
    """
    model = Sequential([
        Input(shape=(input_dim,)),  
        Dense(64, activation='relu'), 
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid') 
    ])
    model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def MIATrain(GM_func_class, R_ref_raw, method,
             n=SIZE_N, m=SIZE_M, ns=N_SYNTHETIC_TESTS, k=K_SHADOWS, use_torch=True):
    """
    Implements Algorithm 1 (MIATrain) to train the Membership Inference Attack (MIA) 
    Classifier based on synthetic data features.
    
    This function simulates training a Generative Model (GM) k times on datasets 
    with and without a 'target' record to create a distribution of synthetic data 
    that reveals membership status. The resulting synthetic data features are 
    used to train a final attack classifier (M_attack).

    Args:
        GM_func_class (class): The Generative Model wrapper class 
                               (e.g., `GenerativeModelWrapper`) that implements 
                               the `train` and `sample` methods.
        R_ref_raw (np.ndarray): The raw genotype matrix (strings, Samples x Variants)
                                used as the reference data for shadow model training.
        method (str): The generative method being tested (e.g., 'wgan', 'frequency').
        n (int, optional): Size of the subset of records used to train the GM in each iteration. 
                           Defaults to SIZE_N.
        m (int, optional): Number of synthetic samples generated by the GM for each test set. 
                           Defaults to SIZE_M.
        ns (int, optional): Number of synthetic test sets generated for both the 'in' and 'out' cases. 
                            Defaults to N_SYNTHETIC_TESTS.
        k (int, optional): Number of shadow model iterations (used to build M_attack training data). 
                           Defaults to K_SHADOWS.
        use_torch (bool, optional): If True, uses PyTorch to build and train the attack classifier. 
                                    If False, uses TensorFlow/Keras. Defaults to True.

    Returns:
        tf.keras.Model: The trained MIA Attack Classifier (M_attack) ready for 
                        use in the MIAGain function.
    """
    S_train_X = []
    S_train_y = []

    R_ref_raw = R_ref_raw.astype(object)
    # Input dimension is the number of variants
    input_dim = R_ref_raw.shape[1]
    
    print(f"--- Running MIATrain (k={k}, method={method}) ---")

    for i in range(k):
        # 1. R_i <- R^n (Sample n records from R_ref)
        idx_i = np.random.choice(len(R_ref_raw), size=n, replace=False)
        R_i = R_ref_raw[idx_i] # This is the RAW genotype matrix for the OUT case

        # 2. f_i ~ GM(R_i) (Train GM without target 't')
        GM_out = GM_func_class(input_dim, method=method)
        GM_out.train(R_i)
        
        # 3. Generate ns synthetic test sets S^m_j for the OUT case
        for j in range(ns):
            # 4. S^m_j ~ f_i
            S_m_j = GM_out.sample(m) # S_m_j is now ENCODED data
            S_train_X.append(S_m_j.flatten())
            S_train_y.append(0)

        # 5. R'_i <- R_i U {t} (Simulate adding a target record)
        idx_i_prime = np.random.choice(len(R_ref_raw), size=n + 1, replace=False)
        R_i_prime = R_ref_raw[idx_i_prime] # This is the RAW genotype matrix for the IN case

        # 6. f'_i ~ GM(R'_i) (Train GM with simulated target 't')
        GM_in = GM_func_class(input_dim, method=method)
        GM_in.train(R_i_prime)

        # 7. Generate ns synthetic test sets S^m_j for the IN case
        for j in range(ns):
            # 8. S^m_j ~ f'_i
            S_m_j = GM_in.sample(m) # S_m_j is now ENCODED data
            S_train_X.append(S_m_j.flatten())
            S_train_y.append(1)

    # Convert to NumPy arrays
    X_train_mia = np.array(S_train_X)
    y_train_mia = np.array(S_train_y)
    
    # 9. Train Classifier
    if not use_torch:
        attack_classifier = build_attack_classifier(m * input_dim)
        
        attack_classifier.fit(
            X_train_mia, 
            y_train_mia, 
            epochs=ATTACK_MODEL_PARAMS['epochs'], 
            batch_size=ATTACK_MODEL_PARAMS['batch_size'], 
            verbose=ATTACK_MODEL_PARAMS['verbose']
        )
    else:
        attack_classifier = build_attack_classifier_pytorch(m * input_dim)
        attack_classifier.to(DEVICE)

        # MODIFICATION 4: Convert NumPy data to PyTorch Tensors and move to DEVICE
        X_train_mia_tensor = torch.from_numpy(X_train_mia).float().to(DEVICE)
        # y needs reshaping (e.g., [N,] -> [N, 1]) for BCELoss
        y_train_mia_tensor = torch.from_numpy(y_train_mia).float().reshape(-1, 1).to(DEVICE) 

        # MODIFICATION 5: Create Dataset and DataLoader for batching
        train_dataset = TensorDataset(X_train_mia_tensor, y_train_mia_tensor)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=ATTACK_MODEL_PARAMS['batch_size'], 
            shuffle=True
        )
        
        # MODIFICATION 6: Define PyTorch Loss and Optimizer (replaces model.compile)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(attack_classifier.parameters())
        
        # MODIFICATION 7: Custom PyTorch Training Loop (replaces model.fit)
        attack_classifier.train()
        for epoch in range(ATTACK_MODEL_PARAMS['epochs']):
            for inputs, labels in train_loader:
                # 1. Zero the gradients
                optimizer.zero_grad() 
                # 2. Forward pass
                outputs = attack_classifier(inputs)
                # 3. Compute loss
                loss = criterion(outputs, labels)
                # 4. Backward pass
                loss.backward()
                # 5. Update weights
                optimizer.step()
        
        # Set model to evaluation mode after training
        attack_classifier.eval()
    
    print(f"Attack Classifier trained on {len(X_train_mia)} samples.")
    return attack_classifier

### Algorithm 2 `MIAGain` Implementation
def MIAGain(GM_func_class, target_record_raw, X_orig_raw, R_ref_raw, method,
            n=SIZE_N, m=SIZE_M, ns=N_SYNTHETIC_TESTS, k=K_SHADOWS, use_torch=True):
    """
    Implements Algorithm 2 (MIAGain) to measure the privacy protection for a 
    specific target record.

    This function tests the leakage for a target record (t) by training the GM 
    with (R^in_t) and without (R^out_t) t, generating synthetic data from both, 
    and using the trained MIATrain Classifier to distinguish them.

    Args:
        GM_func_class (class): The Generative Model wrapper class.
        target_record_raw (np.ndarray): The 1xV (1 Sample x V Variants) raw string 
                                        matrix of the specific record being tested (t).
        X_orig_raw (np.ndarray): The full raw string matrix of the original dataset.
        R_ref_raw (np.ndarray): The raw string matrix used as reference for MIATrain.
        method (str): The generative method being tested (e.g., 'wgan', 'frequency').
        n (int, optional): Size of the reference dataset subset. Defaults to SIZE_N.
        m (int, optional): Size of the synthetic dataset for each test. Defaults to SIZE_M.
        ns (int, optional): Number of synthetic test sets. Defaults to N_SYNTHETIC_TESTS.
        k (int, optional): Number of shadow model iterations for MIATrain. Defaults to K_SHADOWS.
        use_torch (bool, optional): Flag to indicate if PyTorch should be used. Defaults to True.

    Returns:
        float: The Privacy Gain (PG_t) for the target record, calculated as 
               1 - (Attack Accuracy - 0.5). Higher values (closer to 1.0) indicate 
               better privacy protection.
    """

    # Ensure all input raw data is treated as a string array (dtype=object)
    # This guards against silent coercion during slicing/stacking.
    X_orig_raw = X_orig_raw.astype(object)
    R_ref_raw = R_ref_raw.astype(object)
    target_record_raw = target_record_raw.astype(object)
    
    input_dim = R_ref_raw.shape[1]
    
    # --- Step 1: GM trained WITHOUT the target record t (R^out_t) ---
    
    # Simple exclusion: use X_orig excluding a random sample as R^out_t 
    # (Since we can't easily find a target_record_raw in a numpy array of strings, 
    # we take X_orig_raw and exclude the last sample as a placeholder for 't').
    
    # Target t is assumed to be the last row of X_orig_raw for this setup
    target_record_t_temp = X_orig_raw[-1].reshape(1, -1)
    R_out_t = X_orig_raw[:-1] # X_orig excluding the last sample (our mock R^out_t)

    # 1. f_out ~ GM(R^out_t)
    GM_out = GM_func_class(input_dim, method=method)
    GM_out.train(R_out_t)
    
    # 2. S_test_out: Generate ns synthetic test sets S_i (label 0)
    S_test_out_X = []
    for i in range(ns):
        # 3. S_i ~ f_out
        S_i = GM_out.sample(m)
        S_test_out_X.append(S_i.flatten())
    S_test_out_X = np.array(S_test_out_X)


    # --- Step 2: GM trained WITH the target record t (R^in_t) ---
    # 5. R^in_t <- R^out_t U {t}
    # R_in_t = np.vstack([R_out_t, target_record_t_temp]) # X_orig including the target sample
    R_in_t = np.vstack([R_out_t.astype(object), target_record_t_temp.astype(object)])
    
    # 6. f_in ~ GM(R^in_t)
    GM_in = GM_func_class(input_dim, method=method)
    GM_in.train(R_in_t)
    
    # 7. S_test_in: Generate ns synthetic test sets S_i (label 1)
    S_test_in_X = []
    for i in range(ns):
        # 8. S_i ~ f_in
        S_i = GM_in.sample(m)
        S_test_in_X.append(S_i.flatten())
    S_test_in_X = np.array(S_test_in_X)
    
    # Combine synthetic test data
    S_test = np.vstack([S_test_out_X, S_test_in_X])
    L_test = np.concatenate([np.zeros(ns), np.ones(ns)])

    S_test_tensor = torch.from_numpy(S_test).float().to(DEVICE)

    # --- Step 3: Attack Execution ---
    # 10. MIATt <- MIATrain(...)
    # R_ref_raw is the raw genotype matrix for the attack training
    MIATt = MIATrain(GM_func_class, R_ref_raw, method, n=n, m=m, ns=ns, k=k, use_torch=use_torch)
    
    if not use_torch:
        # --- Keras / TensorFlow Prediction ---
        # Input S_test must be a NumPy array.
        P_pred = MIATt.predict(S_test)
        
    else:
        # --- PyTorch Prediction ---
        S_test_tensor = torch.from_numpy(S_test).float().to(DEVICE)

        # Model should already be in .eval() from MIATrain, but call it again for safety.
        MIATt.eval() 
        with torch.no_grad():
            P_pred_tensor = MIATt(S_test_tensor)

        P_pred = P_pred_tensor.cpu().numpy()
    
    # Calculate the Attack Accuracy (A_t) on the target t
    A_t = accuracy_score(L_test, np.round(P_pred))
    
    Advantage_t = A_t - 0.5
    PG_t = 1 - Advantage_t # Privacy Gain (Higher is better)
    
    print("\n--- MIAGain Results for Target Record t ---")
    print(f"Attack Accuracy (A_t): {A_t:.4f}")
    print(f"Attack Advantage: {Advantage_t:.4f} (Higher is worse)")
    print(f"Privacy Gain (PG_t): {PG_t:.4f} (Higher is better, Max 1.0)")
    
    return A_t, Advantage_t, PG_t

### Wrapper Function for MIAGain for a Single Target Record ---
def measure_privacy_for_target( target_record_index: int,  vcf_orig_path: str,  generative_method: str,  output_filepath: str,  tested_samples: int, tested_variants: int, GM_wrapper_class=GenerativeModelWrapper, use_torch: bool = True,
) -> str:
    """
    Measures the Membership Inference Attack (MIA) Privacy Gain for a single target record (t) and a specified generative method.

    Args:
        target_record_index (int): The 0-based index of the target record (t) within the VCF_ORIG file.
        vcf_orig_path (str): Filepath to the original (real) VCF data.
        generative_method (str): The method to be evaluated (e.g., 'wgan', 'frequency').
        tested_samples (int): The number of samples in the original dataset used for testing.
        tested_variants (int): The number of variants in the original dataset used for testing.
        GM_wrapper_class (class, optional): The GenerativeModelWrapper class. Defaults to GenerativeModelWrapper.
        output_filepath (str): The path to the file where results will be appended.
        use_torch (bool, optional): Whether to use the PyTorch attack classifier. Defaults to True.
    Returns:
        str: The path to the file where the results were written.
    """
    
    print(f"--- Running MIA: Index={target_record_index}, Method={generative_method} ---")
    
    # --- Initialize Variables for Writing ---
    accuracy, advantage, privacy_gain = np.nan, np.nan, np.nan
    # privacy_gain = np.nan
    execution_time = np.nan
    status = "FAILURE"
    
    # --- 1. Load and Prepare Data ---
    X_original_raw = None
    try:
        orig_variants = load_vcf_variants(vcf_orig_path)
        X_original_raw = extract_genotype_matrix(orig_variants).astype(object) 
    except Exception as e:
        status = "VCF_LOAD_FAILURE"
        print(f"ERROR during VCF loading/extraction: {e}. Skipping.")
        # Proceed directly to writing the failure status
        pass

    # Only proceed with MIAGain if VCF load was successful
    if status != "VCF_LOAD_FAILURE" and X_original_raw is not None:
        R_ref_raw = X_original_raw
        X_orig_raw = X_original_raw

        if target_record_index >= X_original_raw.shape[0]:
            status = "INDEX_ERROR"
            print(f"ERROR: Target index {target_record_index} out of bounds ({X_original_raw.shape[0]} samples). Skipping.")
        else:
            target_record_t_raw = X_original_raw[target_record_index].reshape(1, -1) 
            
            # --- 2. Execute MIAGain Attack (With Time Measurement) ---
            start_time = perf_counter() 
            
            try:
                accuracy, advantage, privacy_gain = MIAGain(
                    GM_func_class=GM_wrapper_class, 
                    target_record_raw=target_record_t_raw,
                    X_orig_raw=X_orig_raw,
                    R_ref_raw=R_ref_raw,
                    method=generative_method,
                    n=SIZE_N, m=SIZE_M, ns=N_SYNTHETIC_TESTS, k=K_SHADOWS,
                    use_torch=use_torch
                )
                end_time = perf_counter()
                execution_time = end_time - start_time
                status = "SUCCESS"

            except Exception as e:
                # If the attack fails, record the partial time and the failure status
                end_time = perf_counter()
                execution_time = end_time - start_time
                # error_msg = str(e).replace(',', ';') # Not strictly needed if status is generic
                print(f"ERROR during MIAGain execution: {e}")
        
    # --- 3. Write Results Directly to File ---
    
    # Define the header if the file doesn't exist
    if not os.path.exists(output_filepath):
        header = "target_index\tmethod\tprivacy_gain\tattack_acc\tattack_adv\ttime_s\tstatus\ttested_samples\ttested_variants\n" # UPDATED HEADER
        # header = "target_index\tmethod\tprivacy_gain\ttime_s\tstatus\tn\tm\tns\tk\n"
        with open(output_filepath, 'w') as f:
            f.write(header)
    
    # Prepare data row
    data_row = (f"{target_record_index}\t{generative_method}\t{privacy_gain:.6f}\t{accuracy:.6f}\t{advantage:.6f}\t{execution_time:.4f}\t{status}\t"
                f"{tested_samples}\t{tested_variants}\n") # UPDATED DATA ROW
    # data_row = (f"{target_record_index}\t{generative_method}\t{privacy_gain:.6f}\t{execution_time:.4f}\t{status}\t"
    #             f"{SIZE_N}\t{SIZE_M}\t{N_SYNTHETIC_TESTS}\t{K_SHADOWS}\n")
    
    # Append to file
    with open(output_filepath, 'a') as f:
        f.write(data_row)
        
    print(f"Result written to {output_filepath}")
    
    return output_filepath

# --- MIA using PyTorch
class AttackClassifier(nn.Module):
    """
    PyTorch classifier (M_attack) for the Membership Inference Attack.
    """
    def __init__(self, input_dim):
        super(AttackClassifier, self).__init__()
        # Define the layers
        self.layer_1 = nn.Linear(input_dim, 64)
        self.relu_1 = nn.ReLU()
        self.layer_2 = nn.Linear(64, 32)
        self.relu_2 = nn.ReLU()
        self.output_layer = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Define the forward pass logic
        x = self.relu_1(self.layer_1(x))
        x = self.relu_2(self.layer_2(x))
        x = self.sigmoid(self.output_layer(x))
        return x

def build_attack_classifier_pytorch(input_dim):
    """
    Constructs the PyTorch classifier (M_attack).
    """
    model = AttackClassifier(input_dim)
    return model

# Shadow Pool Training (for Universal Membership Inference Attacks)

def train_universal_pool(R_ref_raw, method, pool_base_dir, K=128, sample_rate=0.5):
    """
    K: Total shadow models to train.
    method: String (e.g., 'wgan', 'vae').
    pool_base_dir: Path where the 'model_pool' should be created.
    """
    N = len(R_ref_raw)
    input_dim = R_ref_raw.shape[1] 
    membership_mask = np.zeros((K, N), dtype=int)
    pool_dir = os.path.join(pool_base_dir, method)
    os.makedirs(pool_dir, exist_ok=True)
    
    for k in range(K):
        print(f"--- Training {method.upper()} Pool Model {k+1}/{K} ---")
        indices = np.random.choice(N, size=int(N * sample_rate), replace=False)
        membership_mask[k, indices] = 1 
        model_wrapper = GenerativeModelWrapper(input_dim, method=method)
        model_wrapper.train(R_ref_raw[indices]) 
        
        model_path = os.path.join(pool_dir, f"shadow_{k:03d}.pt")
        
        # FIX: Save logic for BOTH neural and rule-based models
        if method in ['gan', 'wgan', 'cgan']:
            if model_wrapper.generator is not None and model_wrapper.critic is not None:
                checkpoint = {
                    'generator_state': model_wrapper.generator.state_dict(),
                    'critic_state': model_wrapper.critic.state_dict()
                }
                torch.save(checkpoint, model_path)
        else:
            # For 'shuffle', 'freq', etc., save the internal state/data
            checkpoint = {'raw_data': model_wrapper.raw_data}
            torch.save(checkpoint, model_path)
            
        # Clean up
        if hasattr(model_wrapper, 'generator'): del model_wrapper.generator
        if hasattr(model_wrapper, 'critic'): del model_wrapper.critic
        torch.cuda.empty_cache()
        
    np.save(os.path.join(pool_dir, "membership_mask.npy"), membership_mask)
    print(f"✅ {method.upper()} Pool Complete. Saved at: {pool_dir}")
    return membership_mask

def calculate_lira_privacy(target_idx, target_model_score, pool_scores, membership_mask):
    # 1. Partition
    in_idx = np.where(membership_mask[:, target_idx] == 1)[0]
    out_idx = np.where(membership_mask[:, target_idx] == 0)[0]
    
    in_scores = pool_scores[in_idx]
    out_scores = pool_scores[out_idx]
    
    # 2. Fit Gaussians for BOTH
    mu_in, std_in = np.mean(in_scores), np.std(in_scores) + 1e-6
    mu_out, std_out = np.mean(out_scores), np.std(out_scores) + 1e-6
    
    # 3. Calculate Log-Likelihoods
    # How likely is this score under the 'In' vs 'Out' hypothesis?
    prob_in = norm.pdf(target_model_score, mu_in, std_in)
    prob_out = norm.pdf(target_model_score, mu_out, std_out)
    
    # 4. Membership Score (Likelihood Ratio)
    # A higher ratio means the model MUCH more likely saw the data.
    l_ratio = prob_in / (prob_out + 1e-10)
    
    # Normalize to a 0-1 range for Privacy Gain calculation
    # (Simplified for your metric pipeline)
    membership_prob = l_ratio / (1 + l_ratio) 
    advantage = np.abs(membership_prob - 0.5) * 2
    
    return 1 - advantage

def score_target_records(R_ref_raw, method, pool_base_dir, K=128):
    """
    Simplified Scoring: Uses absolute logic to avoid import resolution errors.
    """
    N = len(R_ref_raw)
    input_dim = R_ref_raw.shape[1]
    pool_dir = os.path.join(pool_base_dir, method)
    all_scores = np.zeros((K, N))
    
    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Prepare data
    encoded_data = torch.from_numpy(encode_genotypes(R_ref_raw)).float().to(device)

    print(f"--- Starting Scoring Phase for {method.upper()} ---")
    
    for k in range(K):
        model_path = os.path.join(pool_dir, f"shadow_{k:03d}.pt")
        
        if not os.path.exists(model_path):
            continue

        model_wrapper = GenerativeModelWrapper(input_dim, method=method)
        checkpoint = torch.load(model_path, map_location=device)
        
        # 2. Logic to handle Neural vs. Rule-Based
        if 'generator_state' in checkpoint:
            # FIX: Use the classes directly if they are in this file.
            # If they are in another file, use: from models import Generator, Critic
            model_wrapper.generator = Generator(model_wrapper.latent_dim, input_dim).to(device)
            model_wrapper.critic = Critic(input_dim).to(device)
            
            model_wrapper.generator.load_state_dict(checkpoint['generator_state'])
            model_wrapper.critic.load_state_dict(checkpoint['critic_state'])
        elif 'raw_data' in checkpoint:
            model_wrapper.raw_data = checkpoint['raw_data']
        
        # 3. Score
        all_scores[k, :] = get_model_scores(model_wrapper, encoded_data)
        
        # 4. Clean VRAM
        if hasattr(model_wrapper, 'generator'): del model_wrapper.generator
        if hasattr(model_wrapper, 'critic'): del model_wrapper.critic
        torch.cuda.empty_cache()
        
    return all_scores

def get_model_scores(model_wrapper, encoded_data):
    """Calculates the 'realness' score. Uses Critic for GANs, similarity for rule-based."""
    
    # 1. Logic for Neural Models (GAN/WGAN/CGAN)
    if hasattr(model_wrapper, 'critic') and model_wrapper.critic is not None:
        model_wrapper.critic.eval()
        with torch.no_grad():
            scores = model_wrapper.critic(encoded_data)
        return scores.flatten().cpu().numpy()
    
    # 2. Logic for Rule-Based Models (Shuffle/Frequency/Hybrid)
    else:
        # If there's no critic, we score based on how many variants 
        # in the 'encoded_data' match the data the model was 'trained' on.
        # This acts as a proxy for the 'realness' score in LiRA.
        
        # Convert encoded_data to numpy if it's a tensor
        if torch.is_tensor(encoded_data):
            data_np = encoded_data.cpu().numpy()
        else:
            data_np = encoded_data

        # model_wrapper.raw_data is what the shuffle/freq models store during .train()
        reference_data = model_wrapper.raw_data
        
        # Calculate a simple intersection/similarity score
        # (How likely is this row to have come from this model's logic?)
        scores = []
        for row in data_np:
            # Simple check: max similarity to any row in reference
            # For shuffle, this effectively detects if a row was copied (rate 0.01)
            matches = np.mean(reference_data == row, axis=1)
            scores.append(np.max(matches))
            
        return np.array(scores)
# ----------------------------

# ----------------------------
# LD with PLINK
def get_LD_from_vcf(vcf_file: str, plink_output_dir: Optional[str] = None, local: bool = False, plink_exec: Optional[str] = None) -> str:
    """
    Calculates Linkage Disequilibrium (LD) from a VCF file using PLINK.

    Args:
        vcf_file (str): Path to the input VCF file
        plink_output_dir (str, optional): Directory for PLINK files. It defaults to a '`plink_output`' subdirectory.
        local (bool): If True, uses the local PLINK executable (`./plink_macos/plink`). 
                      If False, uses the Linux executable (`./plink_linux/plink`).
        plink_exec (str, optional): If provided, uses the specified PLINK executable.

    Returns:
        The path to the generated LD file (.ld).
    """
    
    # --- 1. Define Paths and Executables ---
    
    # Determine the PLINK executable path
    if plink_exec is None:
        plink_exec = '../plink_macos/plink' if local else '../plink_linux/plink'
    
    # Extract the file prefix (e.g., 'real' from 'real.vcf')
    vcf_file_name = vcf_file.split("/")[-1][:-4]

    # Determine the output directory
    if plink_output_dir is None:
        vcf_dir = os.path.dirname(vcf_file)
        # Default to a 'plink_output' subdirectory next to the VCF file
        plink_output_dir = os.path.join(vcf_dir, 'plink_output')
    
    os.makedirs(plink_output_dir, exist_ok=True)
    
    # Define the prefix for PLINK output files
    base_output_prefix = os.path.join(plink_output_dir, vcf_file_name)
    # Define the output prefix for the LD file
    ld_output_prefix = os.path.join(plink_output_dir, f'ld_{vcf_file_name}')
    # The final LD file path to be returned
    final_ld_file = os.path.abspath(ld_output_prefix) + '.ld'
    
    # --- 2. Command 1: Convert VCF to PLINK binary format (.bed, .bim, .fam) ---
    cmd_make_bed = [
        plink_exec, 
        '--vcf', vcf_file, 
        '--make-bed', 
        '--out', base_output_prefix
    ]
    
    print(f"Running VCF to BED conversion: {' '.join(cmd_make_bed)}")
    try:
        subprocess.run(cmd_make_bed, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"Error in PLINK VCF to BED conversion:\n{e.stderr}")
        raise
        
    # --- 3. Command 2: Calculate LD (r-squared) ---
    cmd_calculate_ld = [
        plink_exec, 
        '--bfile', base_output_prefix,
        '--r2',
        '--ld-window', '100', 
        '--ld-window-kb', '1000', 
        '--ld-window-r2', '0', 
        '--out', ld_output_prefix
    ]
    
    print(f"Running LD calculation: {' '.join(cmd_calculate_ld)}")
    try:
        subprocess.run(cmd_calculate_ld, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"Error in PLINK LD calculation:\n{e.stderr}")
        raise
    
    print(f"Successfully generated LD file: {final_ld_file}")
    
    return final_ld_file

def visualize_ld_results(ld_file:str):
    # Read the LD results file
    # ld_data = pd.read_csv(ld_file, delim_whitespace=True)
    ld_data = pd.read_csv(ld_file, sep=r'\s+')
    
    # Create a scatter plot
    fig = px.scatter(ld_data, x='BP_A', y='BP_B', color='R2',
                     labels={'BP_A': 'Base Pair Position A', 'BP_B': 'Base Pair Position B', 'R2': 'LD (R²)'},
                     title='Linkage Disequilibrium (LD) Plot',
                     height=800, width=800)
    
    # Show the plot
    fig.show()

def compare_ld_files_v1(ld_file_original, ld_file_synthetic):
    # Read the LD results files
    ld_data_original = pd.read_csv(ld_file_original, sep=r'\s+')
    ld_data_synthetic = pd.read_csv(ld_file_synthetic, sep=r'\s+')
    
    # Merge the dataframes on common columns
    merged_data = pd.merge(ld_data_original, ld_data_synthetic, on=['BP_A', 'BP_B'], suffixes=('_original', '_synthetic'))
    
    # Calculate 
    # correlation coefficient
    pearson_corr, _ = pearsonr(merged_data['R2_original'], merged_data['R2_synthetic'])
    
    # Calculate Mean Squared Error (MSE)
    mse = mean_squared_error(merged_data['R2_original'], merged_data['R2_synthetic'])
    
    # Print the similarity metrics
    print(f'Pearson Correlation Coefficient: {pearson_corr}')
    print(f'Mean Squared Error: {mse}')
    
    # Create a scatter plot to visualize the comparison
    fig = px.scatter(merged_data, x='R2_original', y='R2_synthetic',
                     labels={'R2_original': 'Original LD (R²)', 'R2_synthetic': 'Synthetic LD (R²)'},
                     title='Comparison of LD (R²) Values',
                     height=800, width=800
                     )
    # Add the line y = x
    fig.add_shape(
        type='line',
        x0=0, y0=0, x1=1, y1=1,
        line=dict(color='Red', dash='dash')
    )
    # Add annotation for the line y = x
    fig.add_annotation(
        x=0.4, y=0.5,
        text='y = x',
        showarrow=False,
        font=dict(color='Red', size=20),
        xanchor='left',
        yanchor='bottom'
    )
    # Show the plot
    fig.show()

def clean_plink_logs(target_dir="./plink_output", preview_only=True):
    """
    Removes all files in the target directory except for LD files (*.ld) 
    and hidden system files (dotfiles).
    
    Parameters:
        target_dir (str): Path to the plink output directory.
        preview_only (bool): If True, only prints what would be deleted. 
                             If False, executes the deletion.
    """
    # Ensure the directory actually exists before proceeding
    if not os.path.exists(target_dir):
        print(f"Directory not found: {target_dir}")
        return

    files_to_delete = []
    
    # List everything inside the directory using the native os library
    for file_name in os.listdir(target_dir):
        # Skip hidden files/dotfiles
        if file_name.startswith('.'):
            continue
            
        full_path = os.path.join(target_dir, file_name)
        
        # Verify it's a file (not a folder) and does not end with .ld
        if os.path.isfile(full_path) and not file_name.endswith('.ld'):
            files_to_delete.append(full_path)

    if not files_to_delete:
        print("No log files found to clean.")
        return

    if preview_only:
        print(f"--- PREVIEW: The following {len(files_to_delete)} files would be deleted ---")
        for path in files_to_delete:
            print(f"[PREVIEW] Would remove: {os.path.basename(path)}")
        print("------------------------------------------------------------------")
        print("To delete these files, re-run with: preview_only=False")
    else:
        print(f"--- DELETING {len(files_to_delete)} FILES ---")
        for path in files_to_delete:
            try:
                os.remove(path)
                print(f"Removed: {os.path.basename(path)}")
            except Exception as e:
                print(f"Error removing {os.path.basename(path)}: {e}")



def compare_ld_files_v2(ld_file_original, ld_file_synthetic):
    # Read the LD results files
    # ld_data_original = pd.read_csv(ld_file_original, delim_whitespace=True)
    ld_data_original = pd.read_csv(ld_file_original, sep=r'\s+')
    # ld_data_synthetic = pd.read_csv(ld_file_synthetic, delim_whitespace=True)
    ld_data_synthetic = pd.read_csv(ld_file_synthetic, sep=r'\s+')
    
    # Merge the dataframes on common columns
    merged_data = pd.merge(ld_data_original, ld_data_synthetic, on=['BP_A', 'BP_B'], suffixes=('_original', '_synthetic'))
    
    # Calculate correlation coefficient
    pearson_corr, _ = pearsonr(merged_data['R2_original'], merged_data['R2_synthetic'])
    
    # Calculate Mean Squared Error (MSE)
    mse = mean_squared_error(merged_data['R2_original'], merged_data['R2_synthetic'])
    
    # Print the similarity metrics
    print(f'Pearson Correlation Coefficient: {pearson_corr}')
    print(f'Mean Squared Error: {mse}')
    
    # Create a scatter plot to visualize the comparison
    plt.figure(figsize=(8, 8))
    plt.scatter(merged_data['R2_original'], merged_data['R2_synthetic'], alpha=0.5)
    plt.plot([0, 1], [0, 1], 'r--')  # Add the line y = x
    plt.xlabel('Original LD (R²)')
    
    approach = ld_file_synthetic.split('/')[-1].split('ld_processed_output_')[-1][:-3].upper()
    plt.ylabel(f'{approach} Synthetic LD (R²)')
    
    # plt.ylabel('Synthetic LD (R²)')
    
    plt.title(f'{approach} Comparison of LD (R²) Values')
    
    # plt.title('Comparison of LD (R²) Values')
    plt.annotate('y = x', xy=(0.4, 0.5), color='red', fontsize=12)
    plt.grid(True)
    plt.show()
    return merged_data

def aggregate_ld_metrics(ld_file_original: str,plink_output_dir: str,output_filepath: str
) -> Optional[str]:
    """
    Calculates the Pearson Correlation Coefficient (PCC) and Mean Squared Error (MSE) 
    of LD (R²) values between the real data and all synthetic methods.

    The final metrics are aggregated into a DataFrame, saved to a TSV file, and the 
    path to the saved file is returned.

    Args:
        ld_file_original: Full path to the original (real) PLINK LD file.
        plink_output_dir: Directory where the synthetic LD files (e.g., 'ld_syn_wgan.ld') are located.
        output_filepath: Path where the final metrics table will be saved (TSV).

    Returns:
        Optional[str]: The path to the saved TSV file containing the PCC and MSE results, or None on error.
    """
    all_metrics: List[dict] = []
    
    original_ld_name = os.path.basename(ld_file_original)
    original_base = original_ld_name.replace('.ld', '')

    # --- 1. Iterate through PLINK Output Directory (where LD files are located) ---
    print(f"Starting LD metric aggregation against baseline: {original_ld_name}")

    try:
        for item_name in os.listdir(plink_output_dir):
            # Check for synthetic LD files (ensure they are not the original)
            if item_name.endswith('.ld') and item_name != original_ld_name:
                ld_file_synthetic = os.path.join(plink_output_dir, item_name)
                # Derive the method name using your logic
                method_name = item_name.replace(original_base, '').replace('.ld', '').replace('_', '').upper()
                print(f"  -> Processing metrics for: {method_name}")
                # --- 2. Calculate Metrics (Logic from your compare_ld_files function) ---
                try:
                    ld_data_original = pd.read_csv(ld_file_original, sep=r'\s+', engine='python')
                    ld_data_synthetic = pd.read_csv(ld_file_synthetic, sep=r'\s+', engine='python')
                    # Merge on common SNP positions
                    merged_data = pd.merge(
                        ld_data_original, 
                        ld_data_synthetic, 
                        on=['BP_A', 'BP_B'], 
                        suffixes=('_original', '_synthetic')
                    )
                    # Clean data and ensure no NaN R2 values remain
                    merged_data = merged_data.dropna(subset=['R2_original', 'R2_synthetic'])
                    # Calculate Pearson Correlation Coefficient (PCC)
                    pearson_corr, _ = pearsonr(merged_data['R2_original'], merged_data['R2_synthetic'])
                    # Calculate Mean Squared Error (MSE)
                    mse = mean_squared_error(merged_data['R2_original'], merged_data['R2_synthetic'])
                    # Store results
                    all_metrics.append({
                        'Method': method_name,
                        'PCC': round(pearson_corr, 5), # type: ignore
                        'MSE': round(mse, 8)
                    })
                    
                except Exception as e:
                    print(f"    ⚠️ Warning: Could not process {item_name}. Error: {e}")

    except FileNotFoundError:
        print(f"❌ ERROR: PLINK output directory not found: {plink_output_dir}")
        return None
    
    # --- 3. Aggregate and Save Results ---
    if not all_metrics:
        print("❌ ERROR: No metrics could be generated.")
        return None

    metrics_df = pd.DataFrame(all_metrics)
    
    # Save to file
    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
    metrics_df.to_csv(output_filepath, sep='\t', index=False)
    
    print(f"✅ Aggregated LD metrics saved successfully to: {output_filepath}")
    
    return output_filepath

def compare_ld_files( ld_file_original: str, ld_file_synthetic: str):
    """
    Reads LD (R²) data from real and synthetic PLINK output files, merges them, and calculates similarity metrics (PCC and MSE).

    Args:
        ld_file_original (str): Path to the real/original LD results file.
        ld_file_synthetic (str): Path to the synthetic LD results file.

    Returns:
        tuple: (
            plt_data (pd.DataFrame): Data containing BP_A, BP_B, R2_original, R2_synthetic,
            pearson_corr (float): Pearson Correlation Coefficient of R2 values,
            mse (float): Mean Squared Error of R2 values
        )
    """
    # Read the LD results files
    ld_data_original = pd.read_csv(ld_file_original, sep=r'\s+')
    ld_data_synthetic = pd.read_csv(ld_file_synthetic, sep=r'\s+')
    
    # Merge the dataframes on common columns (Base Pair positions)
    merged_data = pd.merge(
        ld_data_original, 
        ld_data_synthetic, 
        on=['BP_A', 'BP_B'], 
        suffixes=('_original', '_synthetic')
    )

    # Calculate metrics
    pearson_corr, _ = pearsonr(merged_data['R2_original'], merged_data['R2_synthetic'])
    mse = mean_squared_error(merged_data['R2_original'], merged_data['R2_synthetic'])

    # Print metrics
    print('--- ✨ Comparison Metrics: ---')
    print(f'Pearson Correlation Coefficient (PCC): {pearson_corr:.4f}')
    print(f'Mean Squared Error (MSE): {mse:.4f}')
    
    # Prepare the specific data needed for the plot (subset of the merged data)
    plt_data = merged_data[['BP_A', 'BP_B', 'R2_original', 'R2_synthetic']]
    
    return plt_data, pearson_corr, mse

def plot_ld_comparison(plt_data: pd.DataFrame, pcc, mse: float, output_filepath: Optional[str] = None, use_plotly: bool = False) -> None:
    """
    Generates a scatter plot comparing real vs. synthetic LD (R²) values 
    against Base Pair positions (BP_A and BP_B), using either Matplotlib or Plotly Express.

    Args:
        plt_data: DataFrame containing 'BP_A', 'BP_B', 'R2_original', 'R2_synthetic'.
        pcc: Pearson Correlation Coefficient, included in the plot title.
        mse: Mean Squared Error, included in the plot title.
        output_filepath (Optional[str]): Path where the plot will be saved (Matplotlib only).
        use_plotly (bool): If True, uses Plotly Express for an interactive plot based on BP_A. 
                           If False, uses Matplotlib for the two-panel static plot.

    Returns:
        None: Displays the plot using the chosen library and/or saves it to a file.
    """
    if use_plotly:
        # --- Plotly Express Logic (Only BP_A is used for simplicity) ---
        print('📊 Generating Plotly Express plot (BP_A only)...')
        
        # 1. Melt the data for Plotly (required for the color mapping)
        plt_data_melted = pd.melt(
            plt_data, 
            id_vars=['BP_A'], 
            value_vars=['R2_original', 'R2_synthetic'],
            var_name='R2_Type', 
            value_name='R2_Value'
        )
        
        # 2. Mirror the synthetic R2 values
        plt_data_melted.loc[
            plt_data_melted['R2_Type'] == 'R2_synthetic', 
            'R2_Value'
        ] = -plt_data_melted['R2_Value']
        
        # 3. Create the interactive scatter plot
        title_text = f'Comparison of R² Values vs. BP_A (PCC: {pcc:.4f}, MSE: {mse:.4f})'
        fig = px.scatter(
            plt_data_melted, 
            x='BP_A', 
            y='R2_Value', 
            color='R2_Type',
            title=title_text,
            labels={'R2_Value': 'R² Values (Synthetic Mirrored)', 'BP_A': 'BP_A (Base Pair Position A)'}
        )
        fig.show()

        # Note: Plotly's fig.show() handles displaying the plot in notebooks/browsers.
        # Plotly saving to PNG is often done client-side or requires specific libraries 
        # (like kaleido), so we'll stick to plt.savefig for Matplotlib only.
        
    else:
        # --- Matplotlib Logic (Two-panel plot) ---
        print('📊 Generating Matplotlib static plot (BP_A and BP_B)...')
        fig, axs = plt.subplots(2, 1, figsize=(12, 8)) 

        # Top Subplot: BP_A vs R2
        axs[0].scatter(plt_data['BP_A'], plt_data['R2_original'], label='$R^2$ Original', s=10)
        axs[0].scatter(plt_data['BP_A'], -plt_data['R2_synthetic'], label='$-R^2$ Synthetic', s=10)
        axs[0].set_xlabel('BP_A (Base Pair Position A)')
        axs[0].set_ylabel('$R^2$ Values')
        axs[0].set_title(f'Comparison of $R^2$ Values vs. $BP_A$ (PCC: {pcc:.4f}, MSE: {mse:.4f})')
        axs[0].legend()
        axs[0].grid(True)

        # Bottom Subplot: BP_B vs R2
        axs[1].scatter(plt_data['BP_B'], plt_data['R2_original'], label='$R^2$ Original', s=10)
        axs[1].scatter(plt_data['BP_B'], -plt_data['R2_synthetic'], label='$-R^2$ Synthetic', s=10)
        axs[1].set_xlabel('BP_B (Base Pair Position B)')
        axs[1].set_ylabel('$R^2$ Values')
        axs[1].set_title('Comparison of $R^2$ Values vs. $BP_B$')
        axs[1].legend()
        axs[1].grid(True)

        plt.tight_layout()
        
        # Saving Logic
        if output_filepath:
            try:
                plt.savefig(output_filepath, dpi=300)
                print(f"✅ Plot successfully saved to: {os.path.abspath(output_filepath)}")
            except Exception as e:
                print(f"❌ Error saving plot: {e}")
                
        plt.show()

# ----------------------------

def calculate_ks_score( vcf_orig_path: str, vcf_syn_path: str, distance_func: Callable[[str], Optional[pd.DataFrame]] = calculate_vcf_genetic_distance
) -> float:
    """
    Utility KPI: Calculates the Genetic Distance K-S Statistic between the 
    original and synthetic VCFs. A lower score (closer to 0) indicates higher 
    utility (better preservation of genetic diversity structure).

    Args:
        vcf_orig_path: Path to the original (real) VCF file.
        vcf_syn_path: Path to the synthetic VCF file.
        distance_func: Function used to calculate the pairwise distance matrix 
                       Defaults to `calculate_vcf_genetic_distance`.
    Returns:
        float: The Kolmogorov-Smirnov D-statistic. Returns np.nan on failure.
    """
    print("  -> Calculating Genetic Distance K-S Statistic...")

    # --- 1. Calculate Distance Matrix for Original VCF ---
    try:
        dist_df_orig = distance_func(vcf_orig_path)
        if dist_df_orig is None or dist_df_orig.empty:
            print("  ❌ ERROR: Distance calculation failed or returned empty for original VCF.")
            return np.nan
        # Inline extraction of upper triangle
        dist_orig = dist_df_orig.values[np.triu_indices(len(dist_df_orig), k=1)]
    except Exception as e:
        print(f"  ❌ ERROR processing original VCF for K-S distance: {e}")
        return np.nan

    # --- 2. Calculate Distance Matrix for Synthetic VCF ---
    try:
        dist_df_syn = distance_func(vcf_syn_path)
        if dist_df_syn is None or dist_df_syn.empty:
            print("  ❌ ERROR: Distance calculation failed or returned empty for synthetic VCF.")
            return np.nan
        # Inline extraction of upper triangle
        dist_syn = dist_df_syn.values[np.triu_indices(len(dist_df_syn), k=1)]
    except Exception as e:
        print(f"  ❌ ERROR processing synthetic VCF for K-S distance: {e}")
        return np.nan

    # --- 3. Check for sufficient data ---
    if dist_orig.size < 2 or dist_syn.size < 2:
        print("  ⚠️ WARNING: Insufficient pairwise distances to calculate K-S statistic.")
        return np.nan

    # --- 4. Calculate K-S Statistic ---
    ks_stat, _ = ks_2samp(dist_orig, dist_syn)
    print(f"  ✅ Genetic Distance K-S Statistic (Utility KPI): {ks_stat:.6f}")
    return ks_stat # type: ignore

def calculate_maf(vcf_file_path: str) -> Optional[pd.DataFrame]:
    """
    Calculates the Minor Allele Frequency (MAF) and Alternate Allele Frequency (AAF)
    for each variant in a VCF file.

    It uses dosage encoding (0, 1, 2) to count alternate alleles and excludes
    missing data (NaN) from the frequency calculation.

    Args:
        vcf_file_path: Path to the VCF file.

    Returns:
        Optional[pd.DataFrame]: A DataFrame with columns 'MAF' and 'AAF'
                                indexed by variant position (CHROM:POS),
                                or None on failure.
    """
    print(f"Starting MAF calculation for VCF: {vcf_file_path}")

    # 1. Read VCF and extract data
    try:
        # Assuming read_vcf returns (header_lines, sample_names, variants_data)
        header_lines, sample_names, variants_data = read_vcf(vcf_file_path)
        
        if not variants_data:
            print("⚠️ Warning: No variant data found.")
            return None

        # Extract VCF metadata for indexing
        variant_identifiers = [f"{v[0]}:{v[1]}" for v in variants_data]
        
        # 2. Extract Genotype Matrix (Samples x Variants)
        genotype_matrix_str = extract_genotype_matrix(variants_data)

        # 3. Encode Genotypes to Dosage (0, 1, 2, NaN for missing)
        # We must use the dosage encoding (counting alternate alleles) here.
        dosage_matrix = encode_genotype_dosage(genotype_matrix_str)
        
    except Exception as e:
        print(f"❌ An error occurred during VCF parsing or encoding: {e}")
        return None

    if dosage_matrix is None or dosage_matrix.size == 0:
        print("⚠️ Warning: Encoded dosage matrix is empty.")
        return None

    # Transpose to (Variants x Samples) for easier per-variant calculation
    # Rows are variants, columns are samples.
    variants_x_samples = dosage_matrix.T 
    # num_variants = variants_x_samples.shape[0]

    # --- 4. Calculate Frequencies ---
    
    # Total number of *alternate* alleles (per variant)
    # Sum the dosage (0, 1, or 2) across all samples. np.nansum ignores NaN (missing data).
    alt_allele_counts = np.nansum(variants_x_samples, axis=1) # Shape: (Num_Variants,)

    # Total number of *called* alleles (per variant)
    # Count non-missing genotypes, then multiply by 2 (since each genotype has 2 alleles)
    num_called_genotypes = (~np.isnan(variants_x_samples)).sum(axis=1)
    total_called_alleles = num_called_genotypes * 2 # Shape: (Num_Variants,)
    
    # Calculate Alternate Allele Frequency (AAF)
    # Handle division by zero for variants with 100% missing data
    with np.errstate(divide='ignore', invalid='ignore'):
        aaf = np.where(total_called_alleles > 0, alt_allele_counts / total_called_alleles, np.nan)

    # Calculate Minor Allele Frequency (MAF)
    # MAF is the minimum of AAF and Reference Allele Frequency (RAF = 1 - AAF)
    maf = np.minimum(aaf, 1 - aaf)

    # --- 5. Create Final DataFrame ---
    results_df = pd.DataFrame({
        'AAF': aaf,
        'MAF': maf,
        'Total_Called_Alleles': total_called_alleles
    }, index=variant_identifiers)
    
    # Clean up NaNs from variants with no called data
    results_df = results_df.dropna(subset=['AAF'])

    print(f"✅ MAF calculation complete for {len(results_df)} variants.")
    return results_df

def visualize_maf_distribution(maf_df: pd.DataFrame, title: str, color_label: Optional[str] = None) -> Optional[PXFigure]:
    """
    Generates an interactive Plotly histogram/distribution plot of Minor Allele Frequencies (MAF).

    Args:
        maf_df: A DataFrame containing MAF values (output from calculate_maf), 
                and optionally a column to differentiate between groups (e.g., 'Dataset').
        title: The title for the plot.
        color_label: Optional column name in maf_df to use for coloring and grouping
                     (e.g., 'Dataset' to compare 'Real' vs. 'Synthetic').

    Returns:
        Optional[plotly.express.Figure]: The Plotly figure object, or None if the DataFrame is invalid.
    """
    try:
        # 1. Create the base figure
        fig = px.histogram(
            maf_df, 
            x='MAF', 
            title=title,
            log_y=True,
            histnorm='percent', 
            color=color_label, 
            # Note: We remove 'nbins' here as we will define bins manually below
        )

        # 2. Explicitly define the bin parameters using update_traces
        # This overrides the automatic calculation and forces the first bin to start at 0.
        fig.update_traces(
            xbins=dict(
                # Start the first bin precisely at 0
                start=0, 
                # End the last bin precisely at 0.5
                end=0.5, 
                # Define the bin size (Width). For 10 bins over a range of 0.5: 0.5 / 10 = 0.05
                size=0.05 # Adjustable; 0.05 yields bins like 0.0-0.05, 0.05-0.1, etc.
            )
        )

        # 3. Update layout for clarity and better labels
        fig.update_layout(
            xaxis_title="Minor Allele Frequency (MAF)",
            yaxis_title="Percentage of Variants (%)",
            bargap=0.15, # Gap between bars for visual distinction
            legend_title=color_label if color_label else None
        )
        
        fig.update_xaxes(range=[-0.05, 0.55])
        
        return fig
    
    except Exception as e:
        print(f"An error occurred during Plotly visualization: {e}")
        return None

def calculate_maf_difference(vcf_orig_path: str, vcf_syn_path: str
) -> Optional[float]:
    """
    Utility KPI: Calculates the Mean Absolute Difference (MAD) between the 
    Minor Allele Frequency (MAF) distributions of the real and synthetic VCFs.
    
    A lower score (closer to 0) indicates better preservation of allele frequencies 
    and higher utility.

    Args:
        vcf_orig_path: Path to the original VCF file.
        vcf_syn_path: Path to the synthetic VCF file.

    Returns:
        Optional[float]: The Mean Absolute Difference (MAD), or None on failure.
    """
    print("  -> Calculating MAF distributions and difference...")
    
    # 1. Calculate MAF for REAL VCF (using the provided calculate_maf function)
    maf_real_df = calculate_maf(vcf_orig_path)
    if maf_real_df is None:
        print("  ❌ ERROR: Failed to calculate MAF for real VCF.")
        return None
    
    # 2. Calculate MAF for SYNTHETIC VCF
    maf_syn_df = calculate_maf(vcf_syn_path)
    if maf_syn_df is None:
        print("  ❌ ERROR: Failed to calculate MAF for synthetic VCF.")
        return None
        
    # 3. Merge and Compare
    # Merge on the index (CHROM:POS) to compare MAF only for common variants.
    merged_maf = pd.merge(
        maf_real_df[['MAF']], 
        maf_syn_df[['MAF']], 
        left_index=True, 
        right_index=True,
        suffixes=('_real', '_syn')
    )
    
    if merged_maf.empty:
        print("  ⚠️ WARNING: No common variants found for MAF comparison.")
        return None

    # Calculate Mean Absolute Difference (MAD) between the MAF columns
    mad = (merged_maf['MAF_real'] - merged_maf['MAF_syn']).abs().mean()
    
    print(f"  ✅ MAF Mean Absolute Difference (Utility KPI): {mad:.6f}")
    
    return mad

def create_maf_distribution_table_old( real_maf_df: Optional[pd.DataFrame], syn_maf_df: Optional[pd.DataFrame], nb_bins: int = 10, normalize_vertically: bool = True
) -> Optional[pd.DataFrame]:
    """
    Generates a pivot table showing the percentage distribution of variants across 
    Minor Allele Frequency (MAF) bins for Real vs. Synthetic datasets.

    Args:
        real_maf_df: DataFrame of MAF values for the original (real) data.
        syn_maf_df: DataFrame of MAF values for the synthetic data.
        nb_bins: The number of bins to use for the MAF range (0.0 to 0.5).
        normalize_vertically: 
            If **True** (default and recommended for utility assessment), 
            percentages sum to 100% **vertically** (per dataset column).

    Returns:
        Optional[pd.DataFrame]: A DataFrame showing the percentage distribution 
                                per MAF bin, or None if data is insufficient.
    """
    if real_maf_df.empty or syn_maf_df.empty: # type: ignore
        print("⚠️ Warning: One or both input DataFrames are empty.")
        return None
    
    # The existing check handles the logic:
    if real_maf_df is None or syn_maf_df is None: 
        print("⚠️ Warning: One or both input DataFrames are empty.")
        return None
    # --- 1. Internal Concatenation and Tagging ---
    # Prepare the DataFrames for merging and binning
    real_maf_df_tagged = real_maf_df[['MAF']].copy()
    real_maf_df_tagged['Dataset'] = 'Real'
    
    syn_maf_df_tagged = syn_maf_df[['MAF']].copy()
    syn_maf_df_tagged['Dataset'] = 'Synthetic'

    # We must also ensure we calculate the bins based on *all* unique variants across both
    # For accurate binning, we'll re-tag and use a simple concat for the distribution calculation
    full_combined_df = pd.concat([real_maf_df_tagged, syn_maf_df_tagged])

    # FIX 1: Remove any rows where the MAF calculation itself resulted in NaN.
    # This prevents the unwanted 'NaN' category in the final table index.
    full_combined_df = full_combined_df.dropna(subset=['MAF'])
    
    # --- 2. Define MAF bins and labels ---
    try:
        maf_bins = np.linspace(0, 0.5, nb_bins + 1)
        bin_labels = [
            f"{round(maf_bins[i], 2):.2f}–{round(maf_bins[i+1], 2):.2f}" 
            for i in range(nb_bins)
        ]

        # 3. Create a Categorical Series for the MAF bins
        maf_bin_series = pd.cut(
            full_combined_df['MAF'],
            bins=maf_bins, # type: ignore
            labels=bin_labels,
            include_lowest=True,
        ) # type: ignore

        # 4. Use crosstab to count and pivot
        maf_pivot_df = pd.crosstab(
            index=maf_bin_series, 
            columns=full_combined_df['Dataset'],
            dropna=False 
        )
        
        # FIX 2: Explicitly remove the NaN row from the index if it exists.
        # This handles values that fall outside the [0.0, 0.5] range during pd.cut.
        if np.nan in maf_pivot_df.index:
             maf_pivot_df = maf_pivot_df.drop(index=np.nan)
             print("Removed ⚠️ NaN index category (variants outside [0.0, 0.5] range).")
             
        # 5. Normalize based on the boolean flag
        if normalize_vertically:
            # Vertical normalization: Columns sum to 100%. (Recommended for utility)
            maf_pivot_percent = maf_pivot_df.div(maf_pivot_df.sum(axis=0), axis=1) * 100
            print("Normalization: Vertical (Columns sum to 100%)")
        else:
            # Horizontal normalization: Rows sum to 100%.
            maf_pivot_percent = maf_pivot_df.div(maf_pivot_df.sum(axis=1), axis=0) * 100
            print("Normalization: Horizontal (Rows sum to 100%)")
            
        return maf_pivot_percent.round(2)

    except Exception as e:
        print(f"❌ An error occurred during MAF table creation: {e}")
        return None

def create_maf_distribution_table( real_vcf_path: str, syn_vcf_repo_path: str, output_filepath: str, nb_bins: int = 10, output_in_percentage: bool = True, normalize_vertically: bool = True   
) -> Optional[pd.DataFrame]:
    """
    Compares the MAF distribution of variants between an original (real) VCF file and multiple synthetic VCF files.
    
    Args:
        real_vcf_path: Path to the original (real) VCF file.
        syn_vcf_repo_path: Directory path containing all synthetic VCF files.
        output_filepath: Path where the final comparison table will be saved (TSV).
        nb_bins: The number of equally spaced bins to divide the MAF range (0.0 to 0.5) into. 
                 Default is 10 (creating bins like 0.0-0.05, 0.05-0.10, etc.).
        output_in_percentage: If True (default), the table values are normalized to percentages.
                              If False, the table values represent the raw count of variants in each bin.
        normalize_vertically: Controls how percentages are calculated when `output_in_percentage=True`.
                              If True (default), percentages sum to 100% **vertically** (down each dataset column), 
                              representing the proportion of variants *within* that dataset.
                              If False, percentages sum to 100% **horizontally** (across each MAF bin row).
        
    Returns:
        Optional[pd.DataFrame]: The resulting pivoted comparison table (counts or percentages), 
                                or None if no valid MAF data could be processed.
    """
    all_maf_dfs = []
    real_vcf_name = os.path.basename(real_vcf_path)

    # --- 1. Calculate and Tag All DataFrames ---

    # Real Data
    print(f"Calculating MAF for REAL data: {real_vcf_name}")
    real_maf_df = calculate_maf(real_vcf_path) 
    if real_maf_df is not None:
        real_maf_df['Dataset'] = 'Real' 
        all_maf_dfs.append(real_maf_df)

    # Synthetic Data
    print(f"Iterating through synthetic files in: {syn_vcf_repo_path}")
    try:
        for item_name in os.listdir(syn_vcf_repo_path):
            if item_name.endswith('.vcf') and item_name != real_vcf_name:
                syn_vcf_path = os.path.join(syn_vcf_repo_path, item_name)
                method_name = item_name.replace(real_vcf_name.replace('.vcf', ''), '').replace('.vcf', '').replace('_', '').upper()
                
                print(f"  -> Calculating MAF for: {method_name}")
                syn_maf_df = calculate_maf(syn_vcf_path)
                
                if syn_maf_df is not None:
                    syn_maf_df['Dataset'] = method_name
                    all_maf_dfs.append(syn_maf_df)
    except FileNotFoundError:
        print(f"❌ ERROR: Synthetic VCF repository path not found: {syn_vcf_repo_path}")
        return None
    
    if not all_maf_dfs:
        print("❌ ERROR: No MAF data could be processed from any file.")
        return None

    combined_maf_df = pd.concat(all_maf_dfs, ignore_index=True)
    full_combined_df = combined_maf_df[['MAF', 'Dataset']].copy()
    full_combined_df = full_combined_df.dropna(subset=['MAF'])
    
    if full_combined_df.empty:
        print("❌ ERROR: All MAF data was invalid or empty after cleaning.")
        return None

    # --- 2. Binning, Grouping, and Pivoting (COUNT TABLE) ---
    print("Generating MAF comparison table...")
    try:
        maf_bins = np.linspace(0, 0.5, nb_bins + 1)
        bin_labels = [f"{round(maf_bins[i], 2):.2f}–{round(maf_bins[i+1], 2):.2f}" for i in range(nb_bins)]

        full_combined_df['MAF_Bin'] = pd.cut(
            full_combined_df['MAF'], bins=maf_bins, labels=bin_labels, include_lowest=True # type: ignore
        )

        # Group and Count (sets up the base count table)
        grouped_maf_df = full_combined_df.groupby(['MAF_Bin', 'Dataset'], observed=False).size().reset_index(name='Count')

        # Pivot the raw count table
        final_table = grouped_maf_df.pivot_table(
            index='MAF_Bin', 
            columns='Dataset', 
            values='Count',
            fill_value=0, 
            observed=False 
        )
        
        # --- 3. Optional Normalization (Percentage Logic) ---
        if output_in_percentage:
            print("Normalization: Converting counts to percentages.")
            
            if normalize_vertically:
                # Vertical normalization: Columns sum to 100% (recommended)
                final_table = final_table.div(final_table.sum(axis=0), axis=1) * 100
                print("Normalization: Vertical (Columns sum to 100%)")
            else:
                # Horizontal normalization: Rows sum to 100%
                final_table = final_table.div(final_table.sum(axis=1), axis=0) * 100
                print("Normalization: Horizontal (Rows sum to 100%)")
                
            final_table = final_table.round(2)
        
        # --- 4. Reorder Columns to Ensure 'Real' is First ---
        all_cols = final_table.columns.tolist()
        if 'Real' in all_cols:
            all_cols.remove('Real')
            ordered_cols = ['Real'] + all_cols
            final_table = final_table[ordered_cols]

        # --- 5. Save and Return ---
        final_table.to_csv(output_filepath, sep='\t')
        print(f"✅ MAF comparison table saved successfully to: {output_filepath}")
        
        return final_table

    except Exception as e:
        print(f"❌ An error occurred during table generation: {e}")
        return None

# ----------------------------
# Reshape Function 

def run_reshape( input_vcf: str, output_path: str, region: int, seed: int = 13524, generations: int = 8) -> None:
    """
    Executes the RESHAPE haploshuffling tool to generate synthetic genomic data.

    This function wraps the RESHAPE binary to perform recombinative shuffling based 
    on a genetic map. It uses hardcoded paths for the tool binary and the b37 
    genetic maps.

    Args:
        input_vcf: Path to the input VCF file containing real genotypes.
        output_path: Destination path for the generated synthetic VCF.
        region: Chromosome/region number (used to select the corresponding 
            genetic map and internal tool indexing).
        seed: Random seed for reproducibility. Defaults to 13524.
        generations: Number of generations to simulate. Defaults to 8, 
            which is the recommended value for balancing Linkage 
            Disequilibrium (LD) preservation and differential privacy.

    Raises:
        FileNotFoundError: If the input VCF or the hardcoded RESHAPE binary 
            path does not exist.
        subprocess.CalledProcessError: If the RESHAPE binary encounters an 
            error during execution.

    Note:
        This function currently relies on hardcoded paths within the 
        '/data/users/hmohamedsabri/' directory and assumes b37 genetic maps.
    """
    # --- Bin and Map Paths ---
    BIN_PATH = "/data/users/hmohamedsabri/tools/RESHAPE/bin/haploshuffling"
    MAP_TEMPLATE = f"/data/users/hmohamedsabri/tools/RESHAPE/maps/genetic_maps.b37/chr{region}.b37.gmap.gz"
    
    # --- Validation ---
    if not os.path.exists(input_vcf):
        raise FileNotFoundError(f"Input VCF not found: {input_vcf}")
    
    if not os.path.exists(BIN_PATH):
        raise FileNotFoundError(f"Binary not found at {BIN_PATH}")

    # Ensure output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # --- Build and Execute Command ---
    cmd = [
        BIN_PATH,
        "--vcf", input_vcf,
        "--region", str(region),
        "--map", MAP_TEMPLATE,
        "--output", output_path,
        "--seed", str(seed),
        "--gen", str(generations),
    ]
    
    print(f"Executing RESHAPE for Region {region}...")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"Success! Synthetic output saved to: {output_path}")
    except subprocess.CalledProcessError as e:
        print(f"Error during RESHAPE execution:\n{e.stderr}")
        raise

# ----------------------------


