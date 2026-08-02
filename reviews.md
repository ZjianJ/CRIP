The paper "CRIP: Channel Level Representation Injection for Personalized One-Shot Federated Learning" with Number TNNLS-2026-P-48115, that you submitted for possible publication in the IEEE Transactions on Neural Networks and Learning Systems, has been evaluated by a number of reviewers and an Associate Editor.

Based on the referee reports and the Associate Editor's recommendation, I regret to inform you that your paper cannot be accepted and has been rejected.

Due to the large number of submissions, the acceptance rate for this journal is low, and the review process is very selective. This means only the very high quality papers can possibly be accepted, thus some papers with good quality have to be rejected. We hope that the attached reviews are useful for you to further improve your manuscript.

*********************************************************
In view of the reviews and recommendations of the Associate Editor, you may revise your manuscript thoroughly to address the issues raised by the reviewers/Associate Editor and resubmit the revised version (if you wish). Please complete the submission within 90 days, and include the specific responses to the reviewers and the previous paper ID.
*********************************************************

Please NOTE that the resubmission is no guarantee that your paper will be accepted for publication, and it could be rejected if reviewers still have some major technical issues.

Thank you for submitting to the IEEE Transactions on Neural Networks and Learning Systems.


Sincerely,


Yongduan Song
Editor-in-Chief
IEEE Transactions on Neural Networks and Learning Systems
https://mc.manuscriptcentral.com/tnnls
-------------------------------------------------------------------------


BEGINNING OF COMMENTS TO THE AUTHOR(S)
+++++++++++++++++++++++++++++++++++++++

Recommended Decision by Associate Editor: Recommendation #1: Reject & Resubmit

Recommendation #2: Reject & Resubmit

Comments to Author(s) by Associate Editor:
Senior Editor: 1
Comments to the Author:

Methodology and experiment should be improved.

In addition, as similar research has been published in this and other journals during the review process of the manuscript, the authors should compare their method with those most recently published in the related journal(s), which is necessary for justifying the timeliness and relevance of the research results and helping readers better understand the latest advances in the field. The authors should compare their methods with the latest results from the past three years, such as those from TNNLS.
 
Please verify that the manuscript adheres to the journal's length requirements. If the manuscript exceeds the allowed page limit, kindly request the authors to revise it accordingly.
 
Please pay attention to the page limit during the revision process.
The maximum total manuscript length (excluding supplementary materials) with over-length page charge is 15 pages for a regular paper, 21 pages for a survey paper, and 9 pages for a brief paper. For "Comments Papers and Communications" existing rules apply.
 
Refer to the following links for details. https://cis.ieee.org/publications/t-neural-networks-and-learning-systems/tnnls-page-charges
 

Associate Editor: 2
Comments to the Author:
The reviewers are generally positive and see CRIP as a strong OSFL paper with clear writing, an interesting representation-space formulation, and strong results, especially on DomainNet. Main concerns are that the theory relies on strong assumptions, CKA-based semantic alignment is not fully verified, statistical validation is insufficient, comparisons with recent foundation-model OSFL methods are limited, inference cost is not quantified, reproducibility/code access needs checking, and privacy risks from shared feature extractors are not empirically evaluated.

+++++++++++++++++++++

Individual Reviews:

Reviewer(s)' Comments to Author(s):

Reviewer: 1

Comments to the Author
This article proposes CRIP, a personalized framework for domain heterogeneous one shot federated learning (OSFL). This method does not perform parameter aggregation, but utilizes CKA similarity in the representation space for channel wise alignment, and fuses feature representations from other clients through residual injection. The author further provides a theoretical explanation from the perspective of semantic/residual decomposition and verifies the effectiveness of the method on DomainNet, PACS, and Office Home.

Strengths
1. The overall writing of the article is clear and the structure is complete.
2. The direction of representation space personalization has certain practical significance.
3. The experimental results on DomainNet are strong, especially with significant improvements on extreme domain shifts such as Quickdraw.

Weaknesses：
1. The so-called 'semantic/residual decomposition' lacks verifiability
2. Eq. (17) is a very strong assumption
3. The applicability of CKA similarity for cross domain semantic alignment has not been fully demonstrated
4. The difference from existing feature alignment FL work is limited, and a large amount of work has already been done on feature space alignment.


Reviewer: 2

Comments to the Author
A few issues should be addressed before publication:
Please report results over multiple random seeds with standard deviations and statistical significance tests. The reported gains are substantial, and stronger statistical evidence would strengthen the conclusions.
The theoretical analysis depends on the assumption that higher CKA similarity implies smaller semantic discrepancy. While intuitive, this assumption would benefit from additional justification or empirical verification.
The efficiency discussion is largely qualitative. Actual inference latency, FLOPs, and memory measurements should be reported, especially since CRIP requires forwarding inputs through multiple source feature extractors.
Additional comparisons with the most recent foundation-model-based OSFL methods would further strengthen the evaluation.

Reviewer: 3

Comments to the Author
his paper introduces CRIP, a personalized One-Shot Federated Learning (OSFL) framework designed to tackle severe domain heterogeneity. Instead of traditional parameter-level aggregation or relying on public datasets, CRIP operates entirely in the representation space. By exchanging only feature extractors, clients use Centered Kernel Alignment (CKA) on a small local mini-batch to identify transferable channel-wise features from source clients. These aligned features are then integrated into the local model via residual injection, enabling cross-domain knowledge transfer without multi-round communication or parameter modification.
Pros
Innovative Representation-Space Approach: The method effectively addresses domain shifts in OSFL by decoupling semantic components from domain-specific residual noise. It successfully avoids the pitfalls of parameter entanglement that degrade performance in traditional aggregation methods.
Enhanced Privacy and Communication Efficiency: The framework requires only a single communication round and limits transmission strictly to the feature extractor. By eliminating the need to share full models, auxiliary data, or synthetic samples, it substantially narrows the privacy exposure surface.
Strong Theoretical and Empirical Validation: The approach is backed by rigorous theoretical justification explaining its semantic-preserving and denoising properties. Furthermore, extensive experiments demonstrate that it consistently achieves state-of-the-art performance on challenging domain-heterogeneous benchmarks like DomainNet, PACS, and Office-Home.
Cons & Issues
Increased Inference-Time Overhead: The system requires running forward passes through all participating source models to extract intermediate features during inference. This increases FLOPs and latency proportionally to the number of clients compared to a purely local model, which could be a bottleneck in resource-constrained environments.
Sensitivity to Hyperparameters and Calibration Data: The effectiveness of the channel matching relies on having a sufficient local calibration batch. Additionally, the optimal residual injection strength (alpha) varies across different domains (e.g., the Cartoon domain showed some degradation), indicating that a globally fixed alpha parameter might be sub-optimal in highly diverse settings.
Unquantified Residual Privacy Risks: Although sharing only feature extractors reduces the attack surface, the authors acknowledge that intermediate representations may still encode input-level or distributional information. The paper lacks empirical defense evaluations against specific representation-based attacks, such as model inversion or membership inference, to fully quantify this risk.


+++++++++++++++++++++++++++++++++++++++
END OF COMMENTS TO THE AUTHOR(S)