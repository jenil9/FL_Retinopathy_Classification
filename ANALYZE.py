#!/usr/bin/env python3
"""
Diabetic Retinopathy Dataset Analysis Pipeline
Production-quality analysis tool for federated learning research
Supports IDRiD (India) and DATAEU (Europe) datasets
"""

import os
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm
from scipy import stats

warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10


@dataclass
class DatasetConfig:
    """Configuration for a single dataset"""
    name: str
    images_path: str
    labels_path: str
    image_column: str
    label_column: str
    image_extension: str
    append_extension: bool = False


@dataclass
class ImageStats:
    """Statistics for image dimensions and properties"""
    mean_width: float
    mean_height: float
    std_width: float
    std_height: float
    min_width: int
    max_width: int
    min_height: int
    max_height: int
    mean_aspect_ratio: float
    std_aspect_ratio: float


@dataclass
class BrightnessStats:
    """Statistics for image brightness"""
    mean_brightness: float
    std_brightness: float
    median_brightness: float
    min_brightness: float
    max_brightness: float


@dataclass
class DatasetMetrics:
    """Comprehensive metrics for a dataset"""
    dataset_name: str
    total_images: int
    total_annotations: int
    matched_images: int
    missing_images: int
    class_counts: Dict[int, int]
    class_percentages: Dict[int, float]
    imbalance_ratio: float
    skewness: float
    kurtosis: float
    image_stats: ImageStats
    brightness_stats: BrightnessStats
    missing_image_names: List[str]


class DatasetAnalyzer:
    """
    Production-quality analyzer for diabetic retinopathy datasets
    Supports federated learning research with multi-region datasets
    """
    
    def __init__(self, config: DatasetConfig, output_dir: str = "analysis_output"):
        """
        Initialize analyzer with dataset configuration
        
        Args:
            config: DatasetConfig object with dataset parameters
            output_dir: Directory for output files and plots
        """
        self.config = config
        self.output_dir = Path(output_dir)
        self.plots_dir = self.output_dir / "plots"
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize storage
        self.labels_df: Optional[pd.DataFrame] = None
        self.metrics: Optional[DatasetMetrics] = None
        self.image_data: List[Dict[str, Any]] = []
        
    def load_labels(self) -> pd.DataFrame:
        """
        Load label annotations from CSV or XLS file
        
        Returns:
            DataFrame with labels
        """
        print(f"\n{'='*60}")
        print(f"Loading labels for: {self.config.name}")
        print(f"{'='*60}")
        
        labels_path = Path(self.config.labels_path)
        
        if not labels_path.exists():
            raise FileNotFoundError(f"Labels file not found: {labels_path}")
        
        # Load based on file extension
        if labels_path.suffix.lower() == '.csv':
            self.labels_df = pd.read_csv(labels_path)
        elif labels_path.suffix.lower() in ['.xls', '.xlsx']:
            self.labels_df = pd.read_excel(labels_path)
        else:
            raise ValueError(f"Unsupported file format: {labels_path.suffix}")
        
        print(f"✓ Loaded {len(self.labels_df)} annotations")
        print(f"✓ Columns: {list(self.labels_df.columns)}")
        
        return self.labels_df
    
    def analyze_dataset(self) -> DatasetMetrics:
        """
        Perform comprehensive dataset analysis
        
        Returns:
            DatasetMetrics object with all computed statistics
        """
        print(f"\n{'='*60}")
        print(f"Analyzing Dataset: {self.config.name}")
        print(f"{'='*60}")
        
        # Load labels if not already loaded
        if self.labels_df is None:
            self.load_labels()
        
        images_path = Path(self.config.images_path)
        
        # Validate paths
        if not images_path.exists():
            raise FileNotFoundError(f"Images directory not found: {images_path}")
        
        # Extract label information
        image_names = self.labels_df[self.config.image_column].values
        labels = self.labels_df[self.config.label_column].values
        
        # Class distribution analysis
        print("\n[1/6] Analyzing class distribution...")
        class_counts = Counter(labels)
        total_samples = len(labels)
        class_percentages = {k: (v/total_samples)*100 for k, v in class_counts.items()}
        
        # Calculate imbalance ratio (max class / min class)
        imbalance_ratio = max(class_counts.values()) / min(class_counts.values())
        
        # Statistical measures
        skewness = stats.skew(labels)
        kurtosis = stats.kurtosis(labels)
        
        print(f"  ✓ Total annotations: {total_samples}")
        print(f"  ✓ Classes found: {sorted(class_counts.keys())}")
        print(f"  ✓ Imbalance ratio: {imbalance_ratio:.2f}")
        print(f"  ✓ Skewness: {skewness:.3f}")
        
        # Image existence check
        print("\n[2/6] Checking image files...")
        matched_images = 0
        missing_images = []
        
        for img_name in tqdm(image_names, desc="  Validating images"):
            # Construct full image path
            if self.config.append_extension:
                img_filename = f"{img_name}{self.config.image_extension}"
            else:
                img_filename = img_name
            
            img_path = images_path / img_filename
            
            if img_path.exists():
                matched_images += 1
            else:
                missing_images.append(img_name)
        
        print(f"  ✓ Matched: {matched_images}/{total_samples} ({matched_images/total_samples*100:.1f}%)")
        if missing_images:
            print(f"  ⚠ Missing: {len(missing_images)} images")
        
        # Image dimension and brightness analysis
        print("\n[3/6] Analyzing image dimensions...")
        widths, heights, aspect_ratios = [], [], []
        
        # Sample images for analysis (use all if dataset is small)
        sample_indices = range(len(image_names)) if len(image_names) <= 1000 else \
                        np.random.choice(len(image_names), 1000, replace=False)
        
        for idx in tqdm(sample_indices, desc="  Processing images"):
            img_name = image_names[idx]
            
            if self.config.append_extension:
                img_filename = f"{img_name}{self.config.image_extension}"
            else:
                img_filename = img_name
            
            img_path = images_path / img_filename
            
            if img_path.exists():
                try:
                    with Image.open(img_path) as img:
                        width, height = img.size
                        widths.append(width)
                        heights.append(height)
                        aspect_ratios.append(width / height)
                except Exception as e:
                    print(f"  ⚠ Error reading {img_filename}: {e}")
        
        image_stats = ImageStats(
            mean_width=float(np.mean(widths)),
            mean_height=float(np.mean(heights)),
            std_width=float(np.std(widths)),
            std_height=float(np.std(heights)),
            min_width=int(np.min(widths)),
            max_width=int(np.max(widths)),
            min_height=int(np.min(heights)),
            max_height=int(np.max(heights)),
            mean_aspect_ratio=float(np.mean(aspect_ratios)),
            std_aspect_ratio=float(np.std(aspect_ratios))
        )
        
        print(f"  ✓ Mean resolution: {image_stats.mean_width:.0f} x {image_stats.mean_height:.0f}")
        print(f"  ✓ Aspect ratio: {image_stats.mean_aspect_ratio:.3f} ± {image_stats.std_aspect_ratio:.3f}")
        
        # Brightness analysis
        print("\n[4/6] Computing brightness statistics...")
        brightness_values = []
        
        for idx in tqdm(sample_indices, desc="  Analyzing brightness"):
            img_name = image_names[idx]
            
            if self.config.append_extension:
                img_filename = f"{img_name}{self.config.image_extension}"
            else:
                img_filename = img_name
            
            img_path = images_path / img_filename
            
            if img_path.exists():
                try:
                    with Image.open(img_path) as img:
                        # Convert to grayscale for brightness
                        gray = img.convert('L')
                        brightness = np.mean(np.array(gray))
                        brightness_values.append(brightness)
                        
                        # Store for visualization
                        self.image_data.append({
                            'name': img_name,
                            'width': img.size[0],
                            'height': img.size[1],
                            'aspect_ratio': img.size[0] / img.size[1],
                            'brightness': brightness,
                            'label': labels[idx]
                        })
                except Exception as e:
                    pass
        
        brightness_stats = BrightnessStats(
            mean_brightness=float(np.mean(brightness_values)),
            std_brightness=float(np.std(brightness_values)),
            median_brightness=float(np.median(brightness_values)),
            min_brightness=float(np.min(brightness_values)),
            max_brightness=float(np.max(brightness_values))
        )
        
        print(f"  ✓ Mean brightness: {brightness_stats.mean_brightness:.2f}")
        print(f"  ✓ Brightness range: [{brightness_stats.min_brightness:.2f}, {brightness_stats.max_brightness:.2f}]")
        
        # Create metrics object
        self.metrics = DatasetMetrics(
            dataset_name=self.config.name,
            total_images=matched_images,
            total_annotations=total_samples,
            matched_images=matched_images,
            missing_images=len(missing_images),
            class_counts=dict(class_counts),
            class_percentages=class_percentages,
            imbalance_ratio=imbalance_ratio,
            skewness=skewness,
            kurtosis=kurtosis,
            image_stats=image_stats,
            brightness_stats=brightness_stats,
            missing_image_names=missing_images[:100]  # Limit to first 100
        )
        
        print("\n✓ Analysis complete!")
        return self.metrics
    
    def generate_visualizations(self):
        """Generate comprehensive visualization plots"""
        print(f"\n[5/6] Generating visualizations...")
        
        if self.metrics is None:
            raise ValueError("Must run analyze_dataset() before generating visualizations")
        
        # 1. Class distribution bar chart
        self._plot_class_distribution()
        
        # 2. Brightness histogram
        self._plot_brightness_histogram()
        
        # 3. Resolution scatter plot
        self._plot_resolution_scatter()
        
        # 4. Aspect ratio distribution
        self._plot_aspect_ratio_distribution()
        
        print(f"  ✓ Saved {4} visualization plots")
    
    def _plot_class_distribution(self):
        """Plot class distribution bar chart"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        classes = sorted(self.metrics.class_counts.keys())
        counts = [self.metrics.class_counts[c] for c in classes]
        percentages = [self.metrics.class_percentages[c] for c in classes]
        
        bars = ax.bar(classes, counts, color=sns.color_palette("viridis", len(classes)),
                      edgecolor='black', linewidth=1.2)
        
        # Add percentage labels on bars
        for bar, pct in zip(bars, percentages):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{pct:.1f}%',
                   ha='center', va='bottom', fontweight='bold')
        
        ax.set_xlabel('Retinopathy Grade', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Images', fontsize=12, fontweight='bold')
        ax.set_title(f'Class Distribution - {self.metrics.dataset_name}\n'
                    f'Total: {self.metrics.total_images} images | '
                    f'Imbalance Ratio: {self.metrics.imbalance_ratio:.2f}',
                    fontsize=14, fontweight='bold')
        ax.set_xticks(classes)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.plots_dir / f'{self.config.name}_class_distribution.png')
        plt.close()
    
    def _plot_brightness_histogram(self):
        """Plot brightness distribution histogram"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        brightness_values = [img['brightness'] for img in self.image_data]
        
        ax.hist(brightness_values, bins=50, color='steelblue', 
                edgecolor='black', alpha=0.7)
        
        # Add vertical lines for statistics
        ax.axvline(self.metrics.brightness_stats.mean_brightness, 
                  color='red', linestyle='--', linewidth=2, label='Mean')
        ax.axvline(self.metrics.brightness_stats.median_brightness, 
                  color='green', linestyle='--', linewidth=2, label='Median')
        
        ax.set_xlabel('Brightness Value (0-255)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title(f'Brightness Distribution - {self.metrics.dataset_name}\n'
                    f'Mean: {self.metrics.brightness_stats.mean_brightness:.2f} | '
                    f'Std: {self.metrics.brightness_stats.std_brightness:.2f}',
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.plots_dir / f'{self.config.name}_brightness_histogram.png')
        plt.close()
    
    def _plot_resolution_scatter(self):
        """Plot resolution scatter plot"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        widths = [img['width'] for img in self.image_data]
        heights = [img['height'] for img in self.image_data]
        labels = [img['label'] for img in self.image_data]
        
        scatter = ax.scatter(widths, heights, c=labels, cmap='viridis', 
                           alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Retinopathy Grade', fontsize=11, fontweight='bold')
        
        ax.set_xlabel('Width (pixels)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Height (pixels)', fontsize=12, fontweight='bold')
        ax.set_title(f'Image Resolution Distribution - {self.metrics.dataset_name}\n'
                    f'Mean: {self.metrics.image_stats.mean_width:.0f} x '
                    f'{self.metrics.image_stats.mean_height:.0f}',
                    fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.plots_dir / f'{self.config.name}_resolution_scatter.png')
        plt.close()
    
    def _plot_aspect_ratio_distribution(self):
        """Plot aspect ratio distribution"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        aspect_ratios = [img['aspect_ratio'] for img in self.image_data]
        
        ax.hist(aspect_ratios, bins=30, color='coral', 
                edgecolor='black', alpha=0.7)
        
        ax.axvline(self.metrics.image_stats.mean_aspect_ratio, 
                  color='red', linestyle='--', linewidth=2, label='Mean')
        
        ax.set_xlabel('Aspect Ratio (Width/Height)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title(f'Aspect Ratio Distribution - {self.metrics.dataset_name}\n'
                    f'Mean: {self.metrics.image_stats.mean_aspect_ratio:.3f} ± '
                    f'{self.metrics.image_stats.std_aspect_ratio:.3f}',
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.plots_dir / f'{self.config.name}_aspect_ratio.png')
        plt.close()
    
    def save_summary(self):
        """Save analysis summary to CSV and JSON"""
        print(f"\n[6/6] Saving analysis results...")
        
        if self.metrics is None:
            raise ValueError("Must run analyze_dataset() before saving summary")
        
        # Save JSON metadata
        metadata = {
            'dataset_name': self.metrics.dataset_name,
            'total_images': self.metrics.total_images,
            'total_annotations': self.metrics.total_annotations,
            'matched_images': self.metrics.matched_images,
            'missing_images': self.metrics.missing_images,
            'class_distribution': {int(k): int(v) for k, v in self.metrics.class_counts.items()},
            'class_percentages': {int(k): float(v) for k, v in self.metrics.class_percentages.items()},
            'imbalance_ratio': self.metrics.imbalance_ratio,
            'skewness': self.metrics.skewness,
            'kurtosis': self.metrics.kurtosis,
            'image_statistics': asdict(self.metrics.image_stats),
            'brightness_statistics': asdict(self.metrics.brightness_stats),
            'configuration': {
                'images_path': self.config.images_path,
                'labels_path': self.config.labels_path,
                'image_column': self.config.image_column,
                'label_column': self.config.label_column,
                'image_extension': self.config.image_extension
            }
        }
        
        json_path = self.output_dir / f'{self.config.name}_metadata.json'
        with open(json_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"  ✓ Saved metadata: {json_path}")
        
        # Save CSV summary
        summary_data = {
            'Metric': [],
            'Value': []
        }
        
        summary_data['Metric'].extend([
            'Dataset Name',
            'Total Images',
            'Total Annotations',
            'Matched Images',
            'Missing Images',
            'Imbalance Ratio',
            'Skewness',
            'Kurtosis',
            'Mean Width',
            'Mean Height',
            'Mean Aspect Ratio',
            'Mean Brightness',
            'Std Brightness'
        ])
        
        summary_data['Value'].extend([
            self.metrics.dataset_name,
            self.metrics.total_images,
            self.metrics.total_annotations,
            self.metrics.matched_images,
            self.metrics.missing_images,
            f'{self.metrics.imbalance_ratio:.3f}',
            f'{self.metrics.skewness:.3f}',
            f'{self.metrics.kurtosis:.3f}',
            f'{self.metrics.image_stats.mean_width:.1f}',
            f'{self.metrics.image_stats.mean_height:.1f}',
            f'{self.metrics.image_stats.mean_aspect_ratio:.3f}',
            f'{self.metrics.brightness_stats.mean_brightness:.2f}',
            f'{self.metrics.brightness_stats.std_brightness:.2f}'
        ])
        
        # Add class distribution
        for cls in sorted(self.metrics.class_counts.keys()):
            summary_data['Metric'].append(f'Class {cls} Count')
            summary_data['Value'].append(self.metrics.class_counts[cls])
        
        summary_df = pd.DataFrame(summary_data)
        csv_path = self.output_dir / f'{self.config.name}_summary.csv'
        summary_df.to_csv(csv_path, index=False)
        
        print(f"  ✓ Saved summary: {csv_path}")


class MultiDatasetComparator:
    """Compare multiple datasets for federated learning"""
    
    def __init__(self, analyzers: List[DatasetAnalyzer], output_dir: str = "analysis_output"):
        """
        Initialize comparator with multiple analyzers
        
        Args:
            analyzers: List of DatasetAnalyzer objects
            output_dir: Directory for output files
        """
        self.analyzers = analyzers
        self.output_dir = Path(output_dir)
        self.plots_dir = self.output_dir / "plots"
    
    def generate_comparison_plots(self):
        """Generate comparison visualizations across datasets"""
        print(f"\n{'='*60}")
        print("Generating Cross-Dataset Comparisons")
        print(f"{'='*60}\n")
        
        # 1. Side-by-side class distribution
        self._plot_class_distribution_comparison()
        
        # 2. Brightness comparison
        self._plot_brightness_comparison()
        
        # 3. Resolution comparison
        self._plot_resolution_comparison()
        
        # 4. Summary comparison table
        self._create_comparison_table()
        
        print(f"✓ Generated comparison visualizations")
    
    def _plot_class_distribution_comparison(self):
        """Compare class distributions across datasets"""
        fig, axes = plt.subplots(1, len(self.analyzers), figsize=(14, 5))
        
        if len(self.analyzers) == 1:
            axes = [axes]
        
        for idx, analyzer in enumerate(self.analyzers):
            metrics = analyzer.metrics
            classes = sorted(metrics.class_counts.keys())
            counts = [metrics.class_counts[c] for c in classes]
            
            axes[idx].bar(classes, counts, color=sns.color_palette("viridis", len(classes)),
                         edgecolor='black', linewidth=1.2)
            axes[idx].set_xlabel('Retinopathy Grade', fontweight='bold')
            axes[idx].set_ylabel('Count', fontweight='bold')
            axes[idx].set_title(f'{metrics.dataset_name}\n({metrics.total_images} images)',
                              fontweight='bold')
            axes[idx].grid(axis='y', alpha=0.3)
        
        plt.suptitle('Class Distribution Comparison Across Datasets', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'comparison_class_distribution.png', bbox_inches='tight')
        plt.close()
    
    def _plot_brightness_comparison(self):
        """Compare brightness distributions"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for analyzer in self.analyzers:
            brightness_values = [img['brightness'] for img in analyzer.image_data]
            ax.hist(brightness_values, bins=40, alpha=0.5, 
                   label=f"{analyzer.metrics.dataset_name} (μ={analyzer.metrics.brightness_stats.mean_brightness:.1f})",
                   edgecolor='black', linewidth=0.8)
        
        ax.set_xlabel('Brightness Value (0-255)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title('Brightness Distribution Comparison', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'comparison_brightness.png')
        plt.close()
    
    def _plot_resolution_comparison(self):
        """Compare image resolutions"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        dataset_names = []
        mean_widths = []
        mean_heights = []
        
        for analyzer in self.analyzers:
            dataset_names.append(analyzer.metrics.dataset_name)
            mean_widths.append(analyzer.metrics.image_stats.mean_width)
            mean_heights.append(analyzer.metrics.image_stats.mean_height)
        
        x = np.arange(len(dataset_names))
        width = 0.35
        
        ax.bar(x - width/2, mean_widths, width, label='Mean Width', 
              color='steelblue', edgecolor='black')
        ax.bar(x + width/2, mean_heights, width, label='Mean Height',
              color='coral', edgecolor='black')
        
        ax.set_xlabel('Dataset', fontsize=12, fontweight='bold')
        ax.set_ylabel('Pixels', fontsize=12, fontweight='bold')
        ax.set_title('Image Resolution Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(dataset_names)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'comparison_resolution.png')
        plt.close()
    
    def _create_comparison_table(self):
        """Create summary comparison table"""
        comparison_data = {
            'Dataset': [],
            'Total Images': [],
            'Classes': [],
            'Imbalance Ratio': [],
            'Skewness': [],
            'Mean Resolution': [],
            'Mean Brightness': []
        }
        
        for analyzer in self.analyzers:
            m = analyzer.metrics
            comparison_data['Dataset'].append(m.dataset_name)
            comparison_data['Total Images'].append(m.total_images)
            comparison_data['Classes'].append(len(m.class_counts))
            comparison_data['Imbalance Ratio'].append(f'{m.imbalance_ratio:.2f}')
            comparison_data['Skewness'].append(f'{m.skewness:.3f}')
            comparison_data['Mean Resolution'].append(
                f'{m.image_stats.mean_width:.0f}x{m.image_stats.mean_height:.0f}'
            )
            comparison_data['Mean Brightness'].append(
                f'{m.brightness_stats.mean_brightness:.1f}'
            )
        
        df = pd.DataFrame(comparison_data)
        csv_path = self.output_dir / 'dataset_comparison_summary.csv'
        df.to_csv(csv_path, index=False)
        
        print(f"  ✓ Saved comparison table: {csv_path}")
        
        # Also save detailed JSON
        detailed_comparison = {}
        for analyzer in self.analyzers:
            detailed_comparison[analyzer.config.name] = {
                'total_images': analyzer.metrics.total_images,
                'class_distribution': {int(k): int(v) for k, v in analyzer.metrics.class_counts.items()},
                'imbalance_ratio': analyzer.metrics.imbalance_ratio,
                'skewness': analyzer.metrics.skewness,
                'image_stats': asdict(analyzer.metrics.image_stats),
                'brightness_stats': asdict(analyzer.metrics.brightness_stats)
            }
        
        json_path = self.output_dir / 'dataset_comparison_detailed.json'
        with open(json_path, 'w') as f:
            json.dump(detailed_comparison, f, indent=2)
        
        print(f"  ✓ Saved detailed comparison: {json_path}")


def main():
    """Main execution function"""
    print("\n" + "="*70)
    print(" Diabetic Retinopathy Dataset Analysis Pipeline".center(70))
    print(" Federated Learning Research: India vs Europe".center(70))
    print("="*70)
    
    # Dataset configurations
    configs = [
        DatasetConfig(
            name="IDRiD_India",
            images_path="datasets/B. Disease Grading/1. Original Images/a. Training Set",
            labels_path="datasets/B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv",
            image_column="Image name",
            label_column="Retinopathy grade",
            image_extension=".jpg",
            append_extension=True
        ),
        DatasetConfig(
            name="DATAEU_Europe",
            images_path="datasets/DATAEU/Base11",
            labels_path="datasets/DATAEU/Base11/Annotation_Base11.xls",
            image_column="Image name",
            label_column="Retinopathy grade",
            image_extension=".tif",
            append_extension=False
        )
    ]
    
    # Analyze each dataset
    analyzers = []
    
    for config in configs:
        print(f"\n{'#'*70}")
        print(f"# Processing: {config.name}".ljust(69) + "#")
        print(f"{'#'*70}")
        
        analyzer = DatasetAnalyzer(config, output_dir="analysis_output")
        
        try:
            # Run analysis pipeline
            analyzer.analyze_dataset()
            analyzer.generate_visualizations()
            analyzer.save_summary()
            
            analyzers.append(analyzer)
            
            print(f"\n✅ {config.name} analysis completed successfully!")
            
        except Exception as e:
            print(f"\n❌ Error analyzing {config.name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Generate cross-dataset comparisons
    if len(analyzers) > 1:
        print(f"\n{'#'*70}")
        print("# Cross-Dataset Analysis".ljust(69) + "#")
        print(f"{'#'*70}")
        
        comparator = MultiDatasetComparator(analyzers, output_dir="analysis_output")
        comparator.generate_comparison_plots()
    
    # Final summary
    print(f"\n{'='*70}")
    print(" Analysis Complete!".center(70))
    print(f"{'='*70}")
    print(f"\n📁 Output directory: analysis_output/")
    print(f"   ├── plots/                    (visualization plots)")
    print(f"   ├── *_summary.csv             (per-dataset summaries)")
    print(f"   ├── *_metadata.json           (detailed metadata)")
    print(f"   ├── dataset_comparison_summary.csv")
    print(f"   └── dataset_comparison_detailed.json")
    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    main()