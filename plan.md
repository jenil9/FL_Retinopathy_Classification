Title

Federated Learning for Multi-Class Diabetic Retinopathy Classification: A Comparative Study of Global and Personalized Models Using SCAFFOLD

📌 1. Abstract

Diabetic Retinopathy (DR) is a leading cause of preventable blindness worldwide. Deep learning models have demonstrated high accuracy in automated DR classification; however, centralized training requires aggregating medical data, which raises privacy concerns and regulatory challenges. Federated Learning (FL) enables collaborative model training without sharing raw data across institutions.

In this study, we simulate a cross-regional federated learning scenario using two heterogeneous datasets: one representing a European clinical setting and the other representing an Indian clinical setting. We address the non-IID (non-identically distributed) nature of medical data across regions and compare the performance of:

A global federated model trained using SCAFFOLD,

A standard FedAvg baseline,

A personalized federated model with client-specific fine-tuning.

Experimental results demonstrate that personalization improves client-specific performance under distributional shift, while SCAFFOLD mitigates client drift more effectively than FedAvg in heterogeneous environments.

📌 2. Introduction
2.1 Background

Diabetic Retinopathy (DR) is a microvascular complication of diabetes affecting the retina. Early detection is critical to prevent vision loss. Automated image-based classification using Convolutional Neural Networks (CNNs) has shown promising performance.

However, medical datasets are often:

Distributed across hospitals,

Subject to strict privacy regulations,

Heterogeneous due to demographic and equipment differences.

Federated Learning, introduced by Google, enables decentralized training by aggregating locally trained models without sharing raw data.

2.2 Motivation

Medical datasets across Europe and India may differ due to:

Ethnic variations,

Imaging devices,

Clinical screening standards,

Disease severity distribution.

Such heterogeneity creates a non-IID learning environment, which challenges traditional FL methods like FedAvg.

This motivates:

Evaluating advanced FL methods such as SCAFFOLD,

Investigating personalized federated learning strategies.

2.3 Contributions

This paper makes the following contributions:

Simulates a cross-regional federated DR classification setup.

Compares FedAvg and SCAFFOLD under non-IID data.

Evaluates global vs personalized model performance.

Quantifies personalization gains across clients.

📌 3. Related Work
3.1 Diabetic Retinopathy Classification

CNN-based approaches such as:

Microsoft ResNet

Google EfficientNet

have demonstrated high performance on DR classification benchmarks.

3.2 Federated Learning

Federated Averaging (FedAvg) was introduced by H. Brendan McMahan et al. It performs weighted averaging of local model updates.

However, FedAvg struggles under non-IID data due to client drift.

SCAFFOLD (Stochastic Controlled Averaging) introduces control variates to reduce drift and stabilize convergence.

3.3 Personalized Federated Learning

Recent works show that global models may not optimally fit all clients under distribution shift. Personalization techniques include:

Fine-tuning last layers,

Meta-learning approaches,

Multi-head architectures.

📌 4. Methodology
4.1 Problem Definition

We consider 4-class DR classification:

No DR

Mild

Moderate

Severe

Each client holds private dataset:

Client 1: Europe dataset

Client 2: India dataset

Data is assumed non-IID.

4.2 Model Architecture

We use a CNN backbone (e.g., ResNet-50) initialized with ImageNet weights.

Final layer modified to 4 output neurons using softmax activation.

Loss function:

Cross-entropy

Weighted to handle class imbalance

4.3 Federated Learning Setup

Let:

K = number of clients (2)

T = communication rounds

Each round:

Global model sent to clients.

Clients perform E local epochs.

Local weights returned.

Aggregation performed.

4.4 FedAvg

Global update:

𝑤
𝑡
+
1
=
∑
𝑘
=
1
𝐾
𝑛
𝑘
𝑛
𝑤
𝑘
w
t+1
	​

=
k=1
∑
K
	​

n
n
k
	​

	​

w
k
	​


Where:

𝑛
𝑘
n
k
	​

 = dataset size of client k

𝑛
n = total dataset size

4.5 SCAFFOLD

SCAFFOLD introduces control variates:

Global control vector c

Client control vector c_k

Update corrects client drift:

𝑤
𝑘
←
𝑤
𝑘
−
𝜂
(
∇
𝐹
𝑘
(
𝑤
𝑘
)
−
𝑐
𝑘
+
𝑐
)
w
k
	​

←w
k
	​

−η(∇F
k
	​

(w
k
	​

)−c
k
	​

+c)

This reduces divergence caused by non-IID data.

4.6 Personalized Model

After federated training:

Each client fine-tunes final layer locally.

Only classifier head updated.

This produces a personalized model per client.

📌 5. Experimental Setup
5.1 Data Preprocessing

Image resizing (224 × 224)

Normalization

Data augmentation:

Random rotation

Horizontal flip

Brightness adjustment

5.2 Evaluation Metrics

Accuracy

Precision

Recall

F1-score

Confusion matrix

Communication rounds vs accuracy

5.3 Baselines

Local-only training

FedAvg global model

SCAFFOLD global model

Personalized SCAFFOLD model

📌 6. Results

You will populate with tables like:

Model	Europe Accuracy	
Local	xx	xx	xx
FedAvg	xx	xx	xx
SCAFFOLD	xx	xx	xx
Personalized	xx	xx	xx
Expected Observation Section

SCAFFOLD > FedAvg under non-IID

Personalized > Global on client-specific test

Global better on combined dataset

📌 7. Discussion

Discuss:

Impact of heterogeneity

Trade-off between generalization and personalization

Communication efficiency

Limitations (only 2 clients, simulation environment)

📌 8. Conclusion

This study demonstrates that federated learning enables privacy-preserving DR classification across geographically distributed datasets. SCAFFOLD improves convergence stability under non-IID conditions, while personalization enhances client-specific accuracy. These findings suggest that personalized federated approaches are better suited for real-world medical collaborations.

📌 9. Future Work

More clients (multi-hospital simulation)

Differential privacy

Secure aggregation

Transformer-based models

Real-world deployment study

📌 10. References (You Can Include)

McMahan et al., FedAvg

SCAFFOLD paper

DR CNN classification papers

FL personalization survey papers

🔥 Important Tip

To make your paper stand out:

Add:

Label distribution graphs per client

Training convergence plots

