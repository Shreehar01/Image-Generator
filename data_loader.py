import tensorflow as tf
import tensorflow_datasets as tfds
from config import IMG_SIZE

def load_and_preprocess_dataset():
    def preprocess_image(data):
        image = data['image']
        image = tf.cast(image, tf.float32)
        image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE), antialias=True)
        image = (image / 127.5) - 1.0
        return image

    ds = tfds.load('oxford_iiit_pet', split='train', as_supervised=False)
    train_ds = ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    return train_ds