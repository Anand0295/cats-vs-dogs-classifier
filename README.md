# cats-vs-dogs-classifier

10-feature randomforest cat vs dog image classifier using pillow + scikit-learn on streamlit.

## what it does
extracts 10 rgb, edge-density, warm-bias, and center-contrast features via pillow and classifies cat vs dog images with a scikit-learn randomforestclassifier.

## what's not working / current limits
uses lightweight visual feature distributions instead of a heavy 500mb+ cnn weights file to stay within free cloud memory.

## live app
[https://anand0295-cats-vs-dogs-classifier-app-coueoj.streamlit.app/](https://anand0295-cats-vs-dogs-classifier-app-coueoj.streamlit.app/)
