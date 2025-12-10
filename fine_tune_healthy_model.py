import argparse
import os
import random
import sys
import tensorflow as tf
from tensorflow import keras
from code_for_paper.utils import (CustomAUROC, CustomAUPRC, CustomTP, CustomF1Score, create_directory,
                                  setup_logger, evaluate_model)
import numpy as np
import logging
from collections import Counter


def load_data(data_dir):
    try:
        x_train = np.load(os.path.join(data_dir, 'x_train.npy'))
        y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
        x_val = np.load(os.path.join(data_dir, 'x_val.npy'))
        y_val = np.load(os.path.join(data_dir, 'y_val.npy'))
        logging.info(f"Training  number of samples: {x_train.shape[0]}")
        logging.info(f"Training labels distribution: {Counter(np.argmax(y_train, axis=1))}")
        logging.info(f"Validation number of samples: {x_val.shape[0]}")
        logging.info(f"Validation labels distribution: {Counter(np.argmax(y_val, axis=1))}")

        x_train_LDL, x_train_HDL = x_train[:, :10, :], x_train[:, 10:, :]
        x_val_LDL, x_val_HDL = x_val[:, :10, :], x_val[:, 10:, :]

        # input_shapes = {
        #     'ts1': x_train_LDL.shape[1:],
        #     'ts2': x_train_HDL.shape[1:]
        # }

        x_train_dict = {
            'ts1': x_train_LDL,
            'ts2': x_train_HDL
        }

        x_val_dict = {
            'ts1': x_val_LDL,
            'ts2': x_val_HDL
        }

        return x_train_dict, y_train, x_val_dict, y_val

    except:
        logging.error("Training failed")
        sys.exit(1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def fine_tune_model(model_path, data_dir, method, output_dir):
    model = keras.models.load_model(
        model_path,
        custom_objects={
            'CustomAUROC': CustomAUROC,
            'CustomAUPRC': CustomAUPRC,
            'CustomTP': CustomTP,
            'CustomF1Score': CustomF1Score
        }
    )

    x_train, y_train, x_val, y_val = load_data(data_dir)

    y_true = np.argmax(y_val, axis=1)
    num_classes = len(np.unique(y_true))

    if method == 'output_head':
        #  Freeze all layers except the classifier head;
        for layer in model.layers:
            layer.trainable = False
        x = model.layers[-2].output
        new_output = keras.layers.Dense(num_classes, activation='softmax', name='new_output')(x)
        model = keras.models.Model(inputs=model.inputs, outputs=new_output)

    elif method == 'final_block':
        # Freeze all layers except the last block
        n = 10 if args.model == 'fcn' else 50
        for layer in model.layers[:-n]:
            layer.trainable = False
        for layer in model.layers[-n:]:
            layer.trainable = True

    logging.info(f"Number of trainable layers: {sum([layer.trainable for layer in model.layers])}")
    logging.info(f"Trainable layers: {[layer.name for layer in model.layers if layer.trainable]}")

    # Compile the model
    model.compile(
        optimizer=args.optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy',
                 keras.metrics.Precision(name='precision', class_id=1),
                 keras.metrics.Recall(name='recall', class_id=1),
                 CustomAUROC(),
                 CustomAUPRC(),
                 CustomTP(),
                 CustomF1Score()]
    )

    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )
    checkpoint_path = os.path.join(output_dir, 'best_model.keras')
    best_model_checkpoint = keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_loss',
        mode='min',
        save_best_only=True,
        verbose=1
    )

    callbacks = [
        reduce_lr,
        best_model_checkpoint,
    ]

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        callbacks=callbacks,
    )

    best_model = keras.models.load_model(
        checkpoint_path,
        custom_objects={
            'CustomAUROC': CustomAUROC,
            'CustomAUPRC': CustomAUPRC,
            'CustomTP': CustomTP,
            'CustomF1Score': CustomF1Score
        }
    )

    train_metrics = evaluate_model(best_model, x_train, y_train)
    validation_metrics = evaluate_model(best_model, x_val, y_val)

    run_result = {
        **{f"train_{k}": v for k, v in train_metrics.items() if k != "conf_matrix"},
        **{f"validation_{k}": v for k, v in validation_metrics.items() if k != "conf_matrix"},
    }

    logging.info("Run results: %s", run_result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fine-tune a pretrained model on a target dataset using transfer '
                                                 'learning')
    parser.add_argument('--data_dir', type=str, help='Directory containing the dataset')
    parser.add_argument('--log_path', type=str, help='Path to save logs to')
    parser.add_argument('--output_dir', type=str, help='Directory to save the output model')
    parser.add_argument('--model', type=str, default='resnet', choices=['resnet', 'fcn'],
                        help='Model architecture to use'),
    parser.add_argument('--pre_trained_model_path', type=str, required=True,
                        help='Path to the pretrained model (.keras file)')
    parser.add_argument('--method', type=str, choices=['output_head', 'final_block'],
                        help='Method for transfer learning: output_head (freeze all layers except the classifier head),'
                             'final_block (freeze all layers except the final block)')
    parser.add_argument('--learning_rate', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--pooling', type=str, default='avg', choices=['max', 'average'],
                        help='Pooling type to use')
    parser.add_argument('--l2_regularization', type=float, default=0.0,
                        help='L2 kernel regularization factor')
    parser.add_argument('--optimizer', type=str, default='adam', help='Optimizer to use')
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum for SGD optimizer')
    parser.add_argument('--activation', type=str, default='relu', help='Activation function to use')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')

    args = parser.parse_args()

    create_directory(args.output_dir)
    setup_logger(args.log_path if args.log_path is not None else args.output_dir)
    logging.info("\t\t\t\tStarting script")

    logging.info(f"Output directory: {args.output_dir}")
    logging.info(f"Data directory: {args.data_dir}")
    logging.info("Model architecture: %s", args.model)
    logging.info("Fine-tuning method: %s", args.method)
    logging.info(f"Pre-trained model path: {args.pre_trained_model_path}")
    logging.info(f"Seed: {args.seed}")
    set_seed(args.seed)

    model = args.model

    try:
        fine_tune_model(args.pre_trained_model_path, args.data_dir, args.method, args.output_dir)
    except:
        logging.error("Training failed")
        sys.exit(1)
    else:
        create_directory(os.path.join(args.output_dir, 'DONE'))
        logging.info("Training finished successfully")
        sys.exit(0)
    finally:
        logging.info("Script finished")
