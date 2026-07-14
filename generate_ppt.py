"""
Script to generate a professional PowerPoint presentation showcasing the
Federated Meta-Learning project's industrial-level value using Christ_Template.pptx.
"""

import sys
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.dml import MSO_COLOR_TYPE

def delete_all_slides(prs):
    """Safely delete all default slides in the template presentation."""
    id_list = prs.slides._sldIdLst
    while len(id_list) > 0:
        del id_list[0]

def add_title_slide(prs, title_text, subtitle_text):
    """Add a Title slide using layout 0."""
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    
    # Title
    title_placeholder = slide.placeholders[0]
    title_placeholder.text = title_text
    
    # Subtitle
    subtitle_placeholder = slide.placeholders[1]
    subtitle_placeholder.text = subtitle_text
    
    # Format Title
    title_tf = title_placeholder.text_frame
    title_tf.word_wrap = True
    for p in title_tf.paragraphs:
        p.font.name = "Georgia"
        p.font.size = Pt(40)
        p.font.bold = True
        
    # Format Subtitle
    sub_tf = subtitle_placeholder.text_frame
    sub_tf.word_wrap = True
    for p in sub_tf.paragraphs:
        p.font.name = "Arial"
        p.font.size = Pt(18)
        
    return slide

def add_content_slide(prs, title_text, bullets):
    """Add a Content slide using layout 1 (TITLE_AND_BODY)."""
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    
    # Set Title
    title_placeholder = slide.placeholders[0]
    title_placeholder.text = title_text
    title_tf = title_placeholder.text_frame
    for p in title_tf.paragraphs:
        p.font.name = "Georgia"
        p.font.size = Pt(28)
        p.font.bold = True
        
    # Set Body Bullet Points
    body_placeholder = slide.placeholders[1]
    tf = body_placeholder.text_frame
    tf.clear()  # Clear default text
    tf.word_wrap = True
    
    for i, (bullet_text, level) in enumerate(bullets):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
            
        p.level = level
        p.space_after = Pt(8)
        
        run = p.add_run()
        run.text = bullet_text
        run.font.name = "Arial"
        
        # Style formatting based on level
        if level == 0:
            run.font.bold = True
            run.font.size = Pt(16)
        else:
            run.font.size = Pt(14)
            
    return slide

def add_split_content_slide(prs, title_text, col1_bullets, col2_bullets):
    """Add a two-column Content slide by modifying layout 2 (TITLE_ONLY) and adding textboxes."""
    slide = prs.slides.add_slide(prs.slide_layouts[2])
    
    # Set Title
    title_placeholder = slide.placeholders[0]
    title_placeholder.text = title_text
    title_tf = title_placeholder.text_frame
    for p in title_tf.paragraphs:
        p.font.name = "Georgia"
        p.font.size = Pt(28)
        p.font.bold = True
        
    # Add Column 1 (Left)
    left = Inches(0.8)
    top = Inches(1.8)
    width = Inches(5.8)
    height = Inches(5.0)
    
    col1_box = slide.shapes.add_textbox(left, top, width, height)
    tf1 = col1_box.text_frame
    tf1.word_wrap = True
    
    for i, (bullet_text, level) in enumerate(col1_bullets):
        if i == 0:
            p = tf1.paragraphs[0]
        else:
            p = tf1.add_paragraph()
        p.level = level
        p.space_after = Pt(8)
        run = p.add_run()
        run.text = bullet_text
        run.font.name = "Arial"
        if level == 0:
            run.font.bold = True
            run.font.size = Pt(15)
        else:
            run.font.size = Pt(13)
            
    # Add Column 2 (Right)
    left2 = Inches(7.0)
    col2_box = slide.shapes.add_textbox(left2, top, width, height)
    tf2 = col2_box.text_frame
    tf2.word_wrap = True
    
    for i, (bullet_text, level) in enumerate(col2_bullets):
        if i == 0:
            p = tf2.paragraphs[0]
        else:
            p = tf2.add_paragraph()
        p.level = level
        p.space_after = Pt(8)
        run = p.add_run()
        run.text = bullet_text
        run.font.name = "Arial"
        if level == 0:
            run.font.bold = True
            run.font.size = Pt(15)
        else:
            run.font.size = Pt(13)
            
    return slide

def main():
    # Load template
    template_path = "Christ_Template.pptx"
    if not os.path.exists(template_path):
        print(f"Error: Template file '{template_path}' not found.")
        sys.exit(1)
        
    prs = Presentation(template_path)
    delete_all_slides(prs)
    
    # 1. Title Slide
    add_title_slide(
        prs,
        "Federated Meta-Learning for\nPersonalized Pneumonia Detection",
        "Privacy-Preserving Collaborative Medical AI under Non-IID Hospital Data Distributions"
    )
    
    # 2. Executive Summary & The Healthcare Challenge
    add_content_slide(
        prs,
        "The Enterprise Challenge in Medical AI",
        [
            ("The Healthcare Data Wall", 0),
            ("Hospitals hold petabytes of diagnostic data (e.g. Chest X-rays) locked behind secure networks.", 1),
            ("Compliance Constraints", 0),
            ("Regulations like HIPAA, GDPR, and local privacy laws make centralizing clinical datasets legally and logistically prohibitive.", 1),
            ("The Consensus vs. Isolated Training Dilemma", 0),
            ("Isolated training leads to models that overfit and fail on external data.", 1),
            ("Standard centralized AI training is blocked by compliance requirements.", 1),
            ("Enterprise Solution: Federated Learning", 0),
            ("Enables collaborative model training on decentralized hospital data without ever moving patient files out of the local facility's firewall.", 1)
        ]
    )
    
    # 3. Technical Barrier: The Non-IID Challenge
    add_content_slide(
        prs,
        "The Data Heterogeneity (Non-IID) Problem",
        [
            ("Varying Clinical Environments", 0),
            ("Hospitals use different scanning hardware (GE, Siemens, Philips), resolution settings, and patient demographics.", 1),
            ("Statistical Heterogeneity (Non-IID)", 0),
            ("Local datasets are not Identically and Independently Distributed. Class distributions (pneumonia vs. normal) vary wildly.", 1),
            ("Dirichlet Partitioning (α)", 0),
            ("We mathematically model heterogeneity to simulate realistic hospital environments (α = 0.5/0.1 skew).", 1),
            ("Why Standard FL Fails", 0),
            ("Standard Federated Learning (FedAvg) forces a single global consensus model, which generalizes poorly and exhibits high variance across diverse hospital datasets.", 1)
        ]
    )
    
    # 4. Core Innovation: Personalized FL via Meta-Learning
    add_content_slide(
        prs,
        "Personalized Federated Learning via Meta-Learning",
        [
            ("Beyond the One-Size-Fits-All Model", 0),
            ("Instead of training a static global model, we train a model optimized to be easily personalized.", 1),
            ("Per-FedAvg Strategy (Meta-Learning)", 0),
            ("Integrates Model-Agnostic Meta-Learning (MAML) directly with federated optimization.", 1),
            ("Optimal Meta-Initialization (θ₀)", 0),
            ("The server learns a highly responsive parameter initialization that captures the 'core features' of pneumonia detection.", 1),
            ("Few-Shot Adaptation", 0),
            ("Hospitals can customize the global meta-model to their local scanners/demographics with just 1-3 steps of gradient descent on local data, achieving superior local accuracy.", 1)
        ]
    )
    
    # 5. Methodological Strategy: FedAvg vs. FedProx vs. Per-FedAvg
    add_content_slide(
        prs,
        "Methodological Strategy & Comparison",
        [
            ("1. Federated Averaging (FedAvg)", 0),
            ("Key Idea: Weighted average of local client updates based on dataset sizes.", 1),
            ("Limitation: Suffers from model drift and performs poorly in high-skew (Non-IID) environments.", 1),
            ("2. Federated Proximal (FedProx)", 0),
            ("Key Idea: Adds a proximal regularization penalty to restrict local updates from drifting too far from global parameters.", 1),
            ("Limitation: Imposes stability but does not optimize for personalization or localized client accuracy.", 1),
            ("3. Personalized Federated Averaging (Per-FedAvg)", 0),
            ("Key Idea: Optimizes for the performance after one local adaptation step, training the model to be adaptable.", 1),
            ("Industrial Value: Direct support for hospital-specific customization and few-shot personalization.", 1)
        ]
    )
    
    # 6. Architectural Setup: SimpleCNN vs. HybridResNetCNN
    add_split_content_slide(
        prs,
        "Dual-Engine Deep Learning Architectures",
        [
            ("SimpleCNN (Baseline Engine)", 0),
            ("Lightweight 3-Layer Design", 1),
            ("Contains 3 Conv-ReLU-MaxPool blocks (~1.2M parameters).", 2),
            ("Designed for Grayscale Inputs", 1),
            ("Optimized for 28x28 grayscale inputs.", 2),
            ("High-Speed Pipeline Validation", 1),
            ("Enables fast prototyping, testing client-server orchestration, and network communications.", 2),
            ("Fully Trainable Parameters", 1),
            ("All parameters are updated locally.", 2)
        ],
        [
            ("HybridResNetCNN (Enterprise Engine)", 0),
            ("ResNet-18 Backbone", 1),
            ("Leverages pretrained ImageNet features adjusted for grayscale medical images (~11M parameters).", 2),
            ("Targeted Transfer Learning", 1),
            ("Freezes early layers (conv1, bn1, layer1, layer2) to retain general visual filters.", 2),
            ("Trainable deeper layers (layer3, layer4) for clinical adaptation.", 2),
            ("Custom Classification Head", 1),
            ("Features Dropout and Dense layers optimized to prevent local overfitting.", 2)
        ]
    )
    
    # 7. Enterprise Value Metrics (Beyond Standard Accuracy)
    add_content_slide(
        prs,
        "Industrial-Grade Evaluation Metrics",
        [
            ("Clinical Safety & Diagnostics", 0),
            ("Evaluated on Accuracy, F1-Score, and AUC-ROC (area under receiver operating characteristic curve).", 1),
            ("Fairness & Patient Equity", 0),
            ("Uses the Gini Coefficient of client accuracies to measure performance distribution equity.", 1),
            ("Tracks Worst-Client Accuracy to guarantee that smaller, resource-poor clinics receive safe models.", 1),
            ("Network & Bandwidth Efficiency", 0),
            ("Measures Communication Volume (MB transferred per round). Essential for hospital environments with bandwidth constraints.", 1),
            ("Adaptation Efficiency", 0),
            ("Evaluates how quickly (few-shot steps) a new client node can customize the global model to high accuracy.", 1),
            ("Statistical Validation", 0),
            ("Runs paired t-tests and Cohen's d effect sizes to prove that model performance gains are statistically significant.", 1)
        ]
    )
    
    # 8. Empirical Performance Results
    add_content_slide(
        prs,
        "Empirical Results & Clinical Validation",
        [
            ("Stable Federated Convergence", 0),
            ("Successfully trained and aggregated model updates under simulated Dirichlet data skews (α = 0.5).", 1),
            ("Personalization Advantage", 0),
            ("Per-FedAvg (meta-learning) significantly outperforms standard FedAvg on localized validation datasets.", 1),
            ("Robustness to Data Skew", 0),
            ("As data heterogeneity increases (smaller α), standard global models degrade, while personalized models maintain high, safe diagnostic rates.", 1),
            ("Reduced Diagnostic Disparities", 0),
            ("Worst-client accuracy is elevated, ensuring small hospitals do not suffer from lower accuracy due to data scarcity.", 1)
        ]
    )
    
    # 9. Management Dashboard & Clinical Integration
    add_content_slide(
        prs,
        "Ecosystem Management & Deployment",
        [
            ("Interactive Streamlit Dashboard", 0),
            ("Provides complete management visibility into the decentralized training ecosystem.", 1),
            ("Live Monitoring & Visualization", 0),
            ("Visualizes client data distributions (Normal vs. Pneumonia proportions per client node).", 1),
            ("Displays training convergence curves, fairness index metrics, and communication overhead.", 1),
            ("Radiologist Inference Engine", 0),
            ("Clinical portal: upload a Chest X-ray and receive instant normal/pneumonia prediction.", 1),
            ("Explainability and Trust", 0),
            ("Features hooks for model activations, supporting saliency maps (visual heatmaps) to show radiologists which parts of the X-ray the model focused on.", 1)
        ]
    )
    
    # 10. Commercial Impact & Business Value
    add_content_slide(
        prs,
        "Industrial Impact & Business Value",
        [
            ("Zero-Data-Transfer Compliance", 0),
            ("Maintains absolute patient data privacy. Built-in compliance with GDPR, HIPAA, and national healthcare rules, eliminating data-breach liabilities.", 1),
            ("Consortium Network Effect", 0),
            ("Allows independent healthcare networks (hospitals, diagnostic groups) to collaborate. They share model intelligence without exposing proprietary databases.", 1),
            ("Lightweight Edge Adaptation", 0),
            ("The global meta-model is lightweight (~11MB for HybridResNet) and can be personalized on edge medical devices without high-end GPU infrastructure.", 1),
            ("Multi-Modal Extensibility", 0),
            ("The modular software design is built to scale beyond pneumonia detection to CT scans, MRI segmentation, or digital pathology workflows.", 1)
        ]
    )
    
    # Save the presentation
    output_path = "Personalized_Federated_Learning_Pneumonia_Detection_Presentation.pptx"
    prs.save(output_path)
    print(f"Presentation saved successfully to '{output_path}'")

if __name__ == "__main__":
    main()
