# cats-vs-dogs-classifier

lightweight cat vs dog image classifier using pillow + numpy visual features on streamlit.

## what it does
upload a jpg/png/webp image and get a cat vs dog prediction, confidence score, and extracted visual metrics (edge density, warm color bias, luminance contrast).

## what's not working / current limits
uses a fast pillow/numpy heuristic instead of loading a 500mb+ tensorflow cnn so it boots cleanly on free streamlit cloud.

## live app
[https://anand0295-cats-vs-dogs-classifier-app-coueoj.streamlit.app/](https://anand0295-cats-vs-dogs-classifier-app-coueoj.streamlit.app/)
