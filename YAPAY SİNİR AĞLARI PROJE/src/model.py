from sklearn.neural_network import MLPRegressor

def create_model():
    # MLPRegressor for regression tasks
    model = MLPRegressor(hidden_layer_sizes=(64, 32),
                         activation='relu',
                         solver='adam',
                         learning_rate_init=0.001,
                         max_iter=1000,
                         random_state=42,
                         verbose=True)
    return model
