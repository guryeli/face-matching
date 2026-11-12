"""[LEGACY — do not use for scientific reporting]

This script produced the LFW comparison from the project's v1 release.
Known issues:

1. **It does not follow the official protocol.** Instead of LFW View 2
   (10-fold cross validation, 6000 pairs) it uses randomly sampled people
   and "5 random different people"; this does not produce an accuracy that
   can be compared with the literature.
2. **Failed-extraction asymmetry.** After 82/100 failed extractions for
   FaceNet, it compares unequal sample sizes such as 59 same vs 99 same —
   which is not fair.
3. **AUC, EER, and TAR@FAR are missing.** The gold-standard face-verification
   metrics are not reported.
4. **Single-threshold decision.** The fixed grid [0.3, 0.4, ..., 0.8] does
   not select the best threshold inside each fold.

>>> For academic use:
>>>     python eval_lfw.py --pairs pairs.txt --lfw lfw-deepfunneled --make-figures
>>>
>>> The new protocol produces the official pairs.txt + 10-fold CV + ROC/AUC/EER.

This file is kept for backward compatibility; its results **should not be
reported**.
"""

import os
import sys
import cv2
import numpy as np
import json
import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import datetime
from glob import glob
import time
import random

# Import recognizers
sys.path.append(os.path.dirname(__file__))
from ArcFace import ArcFaceRecognizer
from FaceNet import FaceNetRecognizer
try:
    from DeepFace import FaceTransformerRecognizer  # DeepFace implementation
except ImportError:
    from FaceTransformer import FaceTransformerRecognizer  # Fallback to old name


class LFWFaceRecognitionBenchmark:
    def __init__(self, lfw_dir):
        """
        Args:
            lfw_dir: LFW dataset directory (lfw-deepfunneled)
        """
        self.lfw_dir = lfw_dir
        self.thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    
    def select_test_pairs(self, n_people=100, images_per_person=2, min_images=2):
        """
        Select random people and their images for testing
        
        Args:
            n_people: Number of people to select
            images_per_person: Number of images per person
            min_images: Minimum images a person must have to be selected
        
        Returns:
            List of (person_name, [image_paths]) tuples
        """
        print(f"\nSelecting test pairs from LFW dataset...")
        
        # Get all person directories
        person_dirs = [d for d in os.listdir(self.lfw_dir) 
                      if os.path.isdir(os.path.join(self.lfw_dir, d))]
        
        print(f"Total people in dataset: {len(person_dirs)}")
        
        # Filter people with at least min_images
        valid_people = []
        for person in person_dirs:
            person_path = os.path.join(self.lfw_dir, person)
            images = [f for f in os.listdir(person_path) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if len(images) >= min_images:
                valid_people.append((person, images))
        
        print(f"People with at least {min_images} images: {len(valid_people)}")
        
        # Randomly select n_people
        if len(valid_people) < n_people:
            print(f"⚠️  Only {len(valid_people)} valid people available, using all")
            selected_people = valid_people
        else:
            random.seed(42)  # For reproducibility
            selected_people = random.sample(valid_people, n_people)
        
        # Select images_per_person from each person
        test_pairs = []
        for person_name, images in selected_people:
            person_path = os.path.join(self.lfw_dir, person_name)
            
            # Select random images
            selected_images = random.sample(images, min(images_per_person, len(images)))
            image_paths = [os.path.join(person_path, img) for img in selected_images]
            
            test_pairs.append((person_name, image_paths))
        
        print(f"✓ Selected {len(test_pairs)} people with {images_per_person} images each")
        
        return test_pairs
    
    def evaluate_model(self, recognizer, test_pairs):
        """
        Evaluate a face recognition model on LFW pairs
        
        For each person:
        - Extract embeddings from both images
        - Calculate similarity between them (should be high - same person)
        - Calculate similarity with random other person's images (should be low)
        """
        model_name = recognizer.model_name
        
        print(f"\n{'='*80}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*80}\n")
        
        # Statistics
        stats = {
            'model': model_name,
            'total_pairs': len(test_pairs),
            'same_person_similarities': [],  # Same person comparisons
            'diff_person_similarities': [],  # Different person comparisons
            'processing_times': [],
            'failed_extractions': 0,
            'by_threshold': {t: {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0} for t in self.thresholds}
        }
        
        # Extract all embeddings first
        print("Extracting embeddings from all images...")
        embeddings_data = []
        
        for idx, (person_name, image_paths) in enumerate(test_pairs, 1):
            if idx % 20 == 0:
                print(f"Processing person: {idx}/{len(test_pairs)}")
            
            person_embeddings = []
            for img_path in image_paths:
                # Load image
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                # Extract embedding
                start_time = time.time()
                try:
                    embedding = recognizer.extract_embedding(img)
                    processing_time = (time.time() - start_time) * 1000  # ms
                    
                    if embedding is not None:
                        person_embeddings.append(embedding)
                        stats['processing_times'].append(processing_time)
                    else:
                        stats['failed_extractions'] += 1
                except Exception as e:
                    stats['failed_extractions'] += 1
                    continue
            
            if len(person_embeddings) > 0:
                embeddings_data.append((person_name, person_embeddings))
        
        print(f"✓ Successfully extracted embeddings from {len(embeddings_data)} people")
        print(f"  Failed extractions: {stats['failed_extractions']}")
        
        if len(embeddings_data) < 2:
            print("❌ Not enough data to evaluate!")
            return None
        
        # Calculate similarities
        print("\nCalculating similarities...")
        
        # Same person comparisons (positive pairs)
        same_person_count = 0
        for person_name, embeddings in embeddings_data:
            if len(embeddings) >= 2:
                # Compare first image with second image of same person
                sim = recognizer.calculate_similarity(embeddings[0], embeddings[1])
                stats['same_person_similarities'].append(sim)
                same_person_count += 1
                
                # Test against thresholds (positive pair)
                for threshold in self.thresholds:
                    if sim >= threshold:
                        stats['by_threshold'][threshold]['tp'] += 1  # True Positive
                    else:
                        stats['by_threshold'][threshold]['fn'] += 1  # False Negative
        
        print(f"  Same person comparisons: {same_person_count}")
        
        # Different person comparisons (negative pairs)
        # For each person, compare with 5 random other people
        diff_person_count = 0
        n_negative_samples = min(5, len(embeddings_data) - 1)
        
        for i, (person_name, embeddings) in enumerate(embeddings_data):
            if len(embeddings) == 0:
                continue
            
            # Select random other people
            other_indices = list(range(len(embeddings_data)))
            other_indices.remove(i)
            random_others = random.sample(other_indices, min(n_negative_samples, len(other_indices)))
            
            for j in random_others:
                other_person, other_embeddings = embeddings_data[j]
                if len(other_embeddings) == 0:
                    continue
                
                # Compare with first embedding of other person
                sim = recognizer.calculate_similarity(embeddings[0], other_embeddings[0])
                stats['diff_person_similarities'].append(sim)
                diff_person_count += 1
                
                # Test against thresholds (negative pair)
                for threshold in self.thresholds:
                    if sim < threshold:
                        stats['by_threshold'][threshold]['tn'] += 1  # True Negative
                    else:
                        stats['by_threshold'][threshold]['fp'] += 1  # False Positive
        
        print(f"  Different person comparisons: {diff_person_count}")
        
        return stats
    
    def calculate_metrics(self, stats):
        """Calculate performance metrics"""
        if not stats:
            return None
        
        metrics = {
            'same_person': {
                'avg': float(np.mean(stats['same_person_similarities'])) if stats['same_person_similarities'] else 0,
                'min': float(np.min(stats['same_person_similarities'])) if stats['same_person_similarities'] else 0,
                'max': float(np.max(stats['same_person_similarities'])) if stats['same_person_similarities'] else 0,
                'std': float(np.std(stats['same_person_similarities'])) if stats['same_person_similarities'] else 0,
                'count': len(stats['same_person_similarities'])
            },
            'diff_person': {
                'avg': float(np.mean(stats['diff_person_similarities'])) if stats['diff_person_similarities'] else 0,
                'min': float(np.min(stats['diff_person_similarities'])) if stats['diff_person_similarities'] else 0,
                'max': float(np.max(stats['diff_person_similarities'])) if stats['diff_person_similarities'] else 0,
                'std': float(np.std(stats['diff_person_similarities'])) if stats['diff_person_similarities'] else 0,
                'count': len(stats['diff_person_similarities'])
            },
            'avg_processing_time': float(np.mean(stats['processing_times'])) if stats['processing_times'] else 0,
            'failed_extractions': stats['failed_extractions'],
            'threshold_analysis': {}
        }
        
        # Calculate precision, recall, F1 for each threshold
        for threshold, counts in stats['by_threshold'].items():
            tp = counts['tp']
            fp = counts['fp']
            tn = counts['tn']
            fn = counts['fn']
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            accuracy = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0
            
            metrics['threshold_analysis'][str(threshold)] = {
                'precision': float(precision),
                'recall': float(recall),
                'f1': float(f1),
                'accuracy': float(accuracy),
                'tp': int(tp),
                'fp': int(fp),
                'tn': int(tn),
                'fn': int(fn)
            }
        
        return metrics
    
    def print_results(self, stats, metrics):
        """Print formatted results"""
        if not stats or not metrics:
            return
        
        print(f"\n{'─'*80}")
        print(f"Model: {stats['model']}")
        print(f"{'─'*80}")
        print(f"Total Test Pairs: {stats['total_pairs']}")
        print(f"Failed Extractions: {stats['failed_extractions']}")
        print(f"Avg Processing Time: {metrics['avg_processing_time']:.2f}ms\n")
        
        print("Same Person Similarity (should be HIGH):")
        print(f"  Avg: {metrics['same_person']['avg']:.4f}")
        print(f"  Min/Max: {metrics['same_person']['min']:.4f} / {metrics['same_person']['max']:.4f}")
        print(f"  Std: {metrics['same_person']['std']:.4f}")
        print(f"  Count: {metrics['same_person']['count']}\n")
        
        print("Different Person Similarity (should be LOW):")
        print(f"  Avg: {metrics['diff_person']['avg']:.4f}")
        print(f"  Min/Max: {metrics['diff_person']['min']:.4f} / {metrics['diff_person']['max']:.4f}")
        print(f"  Std: {metrics['diff_person']['std']:.4f}")
        print(f"  Count: {metrics['diff_person']['count']}\n")
        
        print("Performance by Threshold:")
        for threshold in sorted([float(t) for t in metrics['threshold_analysis'].keys()]):
            t_str = str(threshold)
            t_metrics = metrics['threshold_analysis'][t_str]
            print(f"  {threshold}: Precision: {t_metrics['precision']:.3f}, "
                  f"Recall: {t_metrics['recall']:.3f}, "
                  f"F1: {t_metrics['f1']:.3f}, "
                  f"Accuracy: {t_metrics['accuracy']:.3f}")
        
        print()
    
    def save_results_json(self, all_results, output_file):
        """Save results to JSON"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"Results saved to: {output_file}")
    
    def create_comparison_charts(self, all_results, output_dir):
        """Create comparison visualization"""
        if not all_results:
            return
        
        models = list(all_results.keys())
        
        # Extract metrics
        same_person_avgs = []
        diff_person_avgs = []
        processing_times = []
        best_f1_scores = []
        
        for model in models:
            metrics = all_results[model]['metrics']
            same_person_avgs.append(metrics['same_person']['avg'])
            diff_person_avgs.append(metrics['diff_person']['avg'])
            processing_times.append(metrics['avg_processing_time'])
            
            # Get best F1 score across thresholds
            best_f1 = max([t['f1'] for t in metrics['threshold_analysis'].values()])
            best_f1_scores.append(best_f1)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('LFW Face Recognition Benchmark - Model Comparison', fontsize=16, fontweight='bold')
        
        # 1. Same Person Similarity
        ax1 = axes[0, 0]
        bars1 = ax1.bar(models, same_person_avgs, color=['#2ecc71', '#3498db', '#e74c3c'][:len(models)])
        ax1.set_ylabel('Average Similarity')
        ax1.set_title('Same Person Similarity (Higher is Better)')
        ax1.set_ylim([0, 1])
        ax1.grid(axis='y', alpha=0.3)
        for i, v in enumerate(same_person_avgs):
            ax1.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. Different Person Similarity
        ax2 = axes[0, 1]
        bars2 = ax2.bar(models, diff_person_avgs, color=['#2ecc71', '#3498db', '#e74c3c'][:len(models)])
        ax2.set_ylabel('Average Similarity')
        ax2.set_title('Different Person Similarity (Lower is Better)')
        ax2.set_ylim([0, 1])
        ax2.grid(axis='y', alpha=0.3)
        for i, v in enumerate(diff_person_avgs):
            ax2.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Processing Time
        ax3 = axes[1, 0]
        bars3 = ax3.bar(models, processing_times, color=['#2ecc71', '#3498db', '#e74c3c'][:len(models)])
        ax3.set_ylabel('Time (ms)')
        ax3.set_title('Avg Processing Time per Image (Lower is Better)')
        ax3.grid(axis='y', alpha=0.3)
        for i, v in enumerate(processing_times):
            ax3.text(i, v + max(processing_times)*0.02, f'{v:.1f}ms', ha='center', va='bottom', fontweight='bold')
        
        # 4. Best F1 Score
        ax4 = axes[1, 1]
        bars4 = ax4.bar(models, best_f1_scores, color=['#2ecc71', '#3498db', '#e74c3c'][:len(models)])
        ax4.set_ylabel('F1 Score')
        ax4.set_title('Best F1 Score (Higher is Better)')
        ax4.set_ylim([0, 1])
        ax4.grid(axis='y', alpha=0.3)
        for i, v in enumerate(best_f1_scores):
            ax4.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        output_file = os.path.join(output_dir, "lfw_comparison_chart.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Comparison chart saved to: {output_file}")
    
    def create_analysis_report(self, all_results, output_file):
        """Create detailed analysis report"""
        if not all_results:
            return
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("LFW FACE RECOGNITION BENCHMARK - DETAILED REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Number of Models Tested: {len(all_results)}\n\n")
            
            # Summary table
            f.write("SUMMARY PERFORMANCE TABLE\n")
            f.write("-"*80 + "\n")
            f.write(f"{'Model':<20} {'Same Person':<15} {'Diff Person':<15} {'Best F1':<12} {'Time':<12}\n")
            f.write("-"*80 + "\n")
            
            for model_name, data in all_results.items():
                metrics = data['metrics']
                same_avg = metrics['same_person']['avg']
                diff_avg = metrics['diff_person']['avg']
                best_f1 = max([t['f1'] for t in metrics['threshold_analysis'].values()])
                proc_time = metrics['avg_processing_time']
                
                f.write(f"{model_name:<20} {same_avg:<15.4f} {diff_avg:<15.4f} "
                       f"{best_f1:<12.4f} {proc_time:<12.2f}ms\n")
            
            f.write("\n\n")
            
            # Detailed analysis for each model
            f.write("DETAILED ANALYSIS\n")
            f.write("="*80 + "\n\n")
            
            for model_name, data in all_results.items():
                stats = data['stats']
                metrics = data['metrics']
                
                f.write(f"Model: {model_name}\n")
                f.write("-"*80 + "\n")
                f.write(f"  Test Pairs: {stats['total_pairs']}\n")
                f.write(f"  Failed Extractions: {stats['failed_extractions']}\n")
                f.write(f"  Avg Processing Time: {metrics['avg_processing_time']:.2f}ms\n\n")
                
                f.write(f"  Same Person Similarity:\n")
                f.write(f"    • Avg: {metrics['same_person']['avg']:.4f}\n")
                f.write(f"    • Min/Max: {metrics['same_person']['min']:.4f} / {metrics['same_person']['max']:.4f}\n")
                f.write(f"    • Std: {metrics['same_person']['std']:.4f}\n")
                f.write(f"    • Count: {metrics['same_person']['count']}\n\n")
                
                f.write(f"  Different Person Similarity:\n")
                f.write(f"    • Avg: {metrics['diff_person']['avg']:.4f}\n")
                f.write(f"    • Min/Max: {metrics['diff_person']['min']:.4f} / {metrics['diff_person']['max']:.4f}\n")
                f.write(f"    • Std: {metrics['diff_person']['std']:.4f}\n")
                f.write(f"    • Count: {metrics['diff_person']['count']}\n\n")
                
                f.write(f"  Performance by Threshold:\n")
                for threshold in sorted([float(t) for t in metrics['threshold_analysis'].keys()]):
                    t_str = str(threshold)
                    t_metrics = metrics['threshold_analysis'][t_str]
                    f.write(f"    • {threshold}: Precision={t_metrics['precision']:.3f}, "
                           f"Recall={t_metrics['recall']:.3f}, "
                           f"F1={t_metrics['f1']:.3f}, "
                           f"Accuracy={t_metrics['accuracy']:.3f}\n")
                
                f.write("\n\n")
            
            # Best model recommendation
            f.write("="*80 + "\n")
            f.write("BEST MODEL RECOMMENDATION\n")
            f.write("="*80 + "\n\n")
            
            # Find best models by different criteria
            best_separation_model = max(all_results.items(), 
                                       key=lambda x: x[1]['metrics']['same_person']['avg'] - 
                                                    x[1]['metrics']['diff_person']['avg'])[0]
            
            best_f1_model = max(all_results.items(),
                               key=lambda x: max([t['f1'] for t in x[1]['metrics']['threshold_analysis'].values()]))[0]
            
            fastest_model = min(all_results.items(),
                               key=lambda x: x[1]['metrics']['avg_processing_time'])[0]
            
            f.write(f"1. BEST DISCRIMINATION: {best_separation_model}\n")
            sep_diff = (all_results[best_separation_model]['metrics']['same_person']['avg'] - 
                       all_results[best_separation_model]['metrics']['diff_person']['avg'])
            f.write(f"   Same-Diff Gap: {sep_diff:.4f}\n\n")
            
            f.write(f"2. HIGHEST F1 SCORE: {best_f1_model}\n")
            best_f1 = max([t['f1'] for t in all_results[best_f1_model]['metrics']['threshold_analysis'].values()])
            f.write(f"   Best F1: {best_f1:.4f}\n\n")
            
            f.write(f"3. FASTEST MODEL: {fastest_model}\n")
            f.write(f"   Processing Time: {all_results[fastest_model]['metrics']['avg_processing_time']:.2f}ms\n\n")
            
            f.write("-"*80 + "\n")
            f.write("OVERALL RECOMMENDATION:\n\n")
            
            # Overall best (balanced)
            best_overall = max(all_results.items(),
                             key=lambda x: (x[1]['metrics']['same_person']['avg'] - 
                                          x[1]['metrics']['diff_person']['avg']) * 
                                          max([t['f1'] for t in x[1]['metrics']['threshold_analysis'].values()]))[0]
            
            f.write(f"In the overall evaluation, the BEST MODEL is: {best_overall}\n\n")
            f.write("This model shows the best balanced performance in terms of accuracy and discriminative power.\n\n")
            
            f.write("RECOMMENDATIONS BY USE CASE:\n\n")
            f.write(f"• If high accuracy is required: {best_f1_model}\n")
            f.write(f"• If real-time processing is required: {fastest_model}\n")
            f.write(f"• For security applications: {best_separation_model}\n")
            f.write(f"• For general-purpose use: {best_overall}\n\n")
            
            f.write("="*80 + "\n")
        
        print(f"Analysis report saved to: {output_file}")


def main():
    # Configuration
    BASE_DIR = "/Users/enesguryeli/Downloads/Yüksek Lisans Tez/PythonArastirmalar"
    LFW_DIR = os.path.join(BASE_DIR, "YuzEslestirme/lfw-deepfunneled")
    OUTPUT_DIR = os.path.join(BASE_DIR, "YuzEslestirme/lfw_results")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*80)
    print("LFW FACE RECOGNITION BENCHMARK")
    print("="*80)
    print()
    
    # Initialize benchmark
    benchmark = LFWFaceRecognitionBenchmark(LFW_DIR)
    
    # Select test pairs
    test_pairs = benchmark.select_test_pairs(n_people=100, images_per_person=2)
    
    # Initialize recognizers
    print("\nLoading face recognition models...")
    recognizers = [
        ArcFaceRecognizer(),
        FaceNetRecognizer(),
        FaceTransformerRecognizer()
    ]
    print()
    
    # Run benchmark
    all_results = {}
    
    for recognizer in recognizers:
        try:
            # Check if recognizer is loaded
            is_loaded = False
            if hasattr(recognizer, 'model') and recognizer.model is not None:
                is_loaded = True
            elif hasattr(recognizer, 'app') and recognizer.app is not None:
                is_loaded = True
            elif hasattr(recognizer, 'deepface') and recognizer.deepface is not None:
                is_loaded = True
            
            if not is_loaded:
                print(f"⚠️  Skipping {recognizer.model_name} - model not loaded")
                continue
            
            stats = benchmark.evaluate_model(recognizer, test_pairs)
            
            if stats:
                metrics = benchmark.calculate_metrics(stats)
                benchmark.print_results(stats, metrics)
                
                all_results[recognizer.model_name] = {
                    'stats': stats,
                    'metrics': metrics
                }
        except Exception as e:
            print(f"Error evaluating {recognizer.model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not all_results:
        print("\n❌ No models were successfully evaluated!")
        return
    
    # Save results
    print("\n" + "="*80)
    print("Saving results...")
    print("="*80 + "\n")
    
    json_file = os.path.join(OUTPUT_DIR, "lfw_results.json")
    benchmark.save_results_json(all_results, json_file)
    
    # Create comparison charts
    benchmark.create_comparison_charts(all_results, OUTPUT_DIR)
    
    # Create analysis report
    analysis_file = os.path.join(OUTPUT_DIR, "lfw_analiz.txt")
    benchmark.create_analysis_report(all_results, analysis_file)
    
    print("\n" + "="*80)
    print("BENCHMARK COMPLETE!")
    print("="*80)
    print(f"\nResults: {OUTPUT_DIR}")
    print(f"  • JSON: {json_file}")
    print(f"  • Chart: {os.path.join(OUTPUT_DIR, 'lfw_comparison_chart.png')}")
    print(f"  • Analysis: {analysis_file}\n")


if __name__ == "__main__":
    main()

