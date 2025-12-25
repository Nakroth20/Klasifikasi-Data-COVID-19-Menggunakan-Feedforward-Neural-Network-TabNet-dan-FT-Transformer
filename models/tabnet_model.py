from pytorch_tabnet.tab_model import TabNetClassifier

def get_tabnet(input_dim, num_classes):
    return TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=5,
        gamma=1.5,
        n_independent=2,
        n_shared=2,
        optimizer_params=dict(lr=2e-2),
        verbose=0
    )
