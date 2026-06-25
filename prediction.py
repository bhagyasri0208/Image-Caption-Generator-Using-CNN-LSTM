import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.image import load_img,img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.applications.vgg16 import VGG16



# Load model and tokenizer

model = load_model(
    "caption_model.h5"
)


tokenizer = pickle.load(
    open("tokenizer.pkl","rb")
)



# CNN model

cnn = VGG16(
    weights="imagenet",
    include_top=False,
    pooling="max"
)



def extract_feature(image_path):

    img = load_img(
        image_path,
        target_size=(224,224)
    )


    img = img_to_array(img)


    img = np.expand_dims(
        img,
        axis=0
    )


    img = preprocess_input(img)


    feature = cnn.predict(
        img,
        verbose=0
    )


    return feature



def generate_caption(image):


    feature = extract_feature(
        image
    )


    caption = "startseq"


    max_length = 34


    for i in range(max_length):


        sequence = tokenizer.texts_to_sequences(
            [caption]
        )


        sequence = pad_sequences(
            sequence,
            maxlen=max_length
        )


        yhat = model.predict(
            [feature,sequence],
            verbose=0
        )


        word_id = np.argmax(
            yhat
        )


        word = tokenizer.index_word.get(
            word_id
        )


        if word is None:
            break


        caption += " " + word


        if word=="endseq":
            break


    return caption



# Test

image = "Flickr8K/Images/dog.jpg"


result = generate_caption(
    image
)


print(
"Generated Caption:"
)


print(result)