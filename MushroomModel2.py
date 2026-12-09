import PySimpleGUI as gui #Uses a built in user infterface 
from PIL import Image
import io
import os
import hashlib #used to in scrapeDatabse to detect duplicate images. 
import json #used to save and load in model information 

# Main libraries actually doing the ML stuff.
import tensorflow as tf
from sklearn.model_selection import train_test_split

#Add in more metric data points include validation aspects
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
        f1_score, confusion_matrix, classification_report, ConfusionMatrixDisplay)

#Helpers
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


"""
What is happening in the import part of the program, 
TensorFlow/Keras is used to build and train the image model. 
Pillow is used to open and preview images within python Gui
PySimpleGUI makes a basic app window. 
sckir-learns is used to split the dataset and calculate the evaluation materics.
NumpPy and Matplotlib is used for predictions and graphs. 
"""

'''Creates the directory of where program finds and stores data'''
# Main directory where MushroomModel2.py is located
PROJECT_DIR = Path(__file__).resolve().parent

# Make directorys to be built in for project. 
DATA_DIR = PROJECT_DIR / "assets" / "data"
MODEL_DIR = PROJECT_DIR / "models"
EVALUATION_DIR = PROJECT_DIR / "evaluation"

# Create directories if they do not already exist in project 
MODEL_DIR.mkdir(exist_ok=True)
EVALUATION_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42 # Reproducibility 
IMAGE_SIZE = (224, 224) # MobileNetV2 image dimensions, makes it so image is a square and not random thing
BATCH_SIZE = 4 # Number of images processed in each batch
EPOCHS = 2 # Maximum number of training epochs 

# Dataset split percentages to work with validation features
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

# Optional image augmentation
USE_AUGMENTATION = False

# Set random seeds with keras learning Helps to make the training results repodcuible
tf.keras.utils.set_random_seed(RANDOM_STATE)

#Stores the image loactions and species lables of mushrooms
imagePaths=[]
imageLabels=[]

#Create GUI to import an image, and how the user interacts with window
def screen():
    image_path = None #Stores loaction of currently uploaded image
    evaluationResults = None #Stores model evaluation results 

    # Create a blank image for resetting the image preview ensure vaild images are being shown 
    blankImage = Image.new("RGBA", (80, 80), (0, 0, 0, 0)) #sizing height and width, and pixel color
    blankBuffer = io.BytesIO() #Temporay store image in memory
    blankImage.save(blankBuffer, format="PNG")
    blankImageData = blankBuffer.getvalue() #retrieves the image data

    #This part makes the layout section in the basic GUI that comes from PYGui libriary
    column = [
        [
            gui.Text("Setting up the model...\nThis could take a minute.",key="-SETUP_TEXT-")
        ],
        [
            gui.Text("Image to scan: ",key="-INPUT_TEXT-",visible=False),
            gui.Input(enable_events=True,key="-IMAGE_INPUT-",visible=False),
            gui.FileBrowse(
                file_types=(
                ("Image Files", "*.png;*.jpg;*.jpeg;*.gif"),),
                target="-IMAGE_INPUT-",key="-FILE_BROWSE-",visible=False)
        ],
        [
            gui.Image(size=(80, 80), key="-IMAGE-") #Make size of top image window 
        ],
        [
            # Display image classification results
            gui.Multiline("Upload an image to begin.",size=(55, 12), key="-IMAGE_TEXT-",disabled=True)
        ],
        [
            gui.Button( "SCAN IMAGE", key="-SCAN_BUTTON-", visible=False),
            gui.Button("CLEAR IMAGE", key="-CLEAR_IMAGE-",visible=False)
        ],
        [
            #Vaildation buttons added in 
            gui.Button("EVALUATE MODEL", key="-EVALUATE_MODEL-",visible=False),
            gui.Button("CONFUSION MATRIX", key="-CONFUSION_MATRIX-",visible=False)
        ],
        [
            gui.Button("TRAINING GRAPHS",key="-TRAINING_GRAPHS-",visible=False),
            gui.Button("EXIT", key="-EXIT-")
        ],
        [
            # Display overall model evaluation results
            gui.Multiline("",size=(65, 18),key="-TEST_RESULT_TEXT-",disabled=True)
        ]
    ]

    layout = [
        [gui.Column(column, key="-IMAGE_COLUMN-", scrollable=True, vertical_scroll_only=True, expand_x=True, expand_y=True, size=(650,650))]
    ]
    
    window = gui.Window("Mushroom Identifier", layout, size=(700,700), finalize=True, resizable=True)
    window.refresh()


    #Set up the model
    print("WORKING ON SETUP") #Show message to user for loading 

    # Collect mushroom images and species names used for cleaning mushroom images
    classNames = scrapeDatabase()

    # Split the dataset into three parts (Training, Validation, Testing)
    (trainPaths, valPaths, testPaths, trainLabels, valLabels, testLabels) = splitDatabase(classNames)

    # Create the training dataset
    trainDataset = makeDataset(trainPaths, trainLabels, augment=USE_AUGMENTATION, shuffle=True)

    # Create the validation dataset
    valDataset = makeDataset(valPaths, valLabels,augment=False,
        shuffle=False
    )

    # Create the testing dataset
    testDataset = makeDataset(testPaths, testLabels, augment=False, shuffle=False)

    # Update the GUI during model training
    window["-SETUP_TEXT-"].update("Training MobileNetV2...\n" "See VS Code terminal for progress.")

    window.refresh()

    # Train the model, collects the training history and store training history which is then saved
    model, history = makeModel(trainDataset, classNames, valDataset)

    # Save the trained model
    saveModel(model,history,classNames)

    # Store evaluation results when available
    evaluationResults = None

    #Open up the UI to be used Make the buttons visubale to the user
    window["-SETUP_TEXT-"].update(visible=False)
    window["-INPUT_TEXT-"].update(visible=True)
    window["-IMAGE_INPUT-"].update(visible=True)
    window["-FILE_BROWSE-"].update(visible=True)
    window["-SCAN_BUTTON-"].update(visible=True) #Change was made here 
    
    # Make the new evaluation buttons available for validation 
    window["-CLEAR_IMAGE-"].update(visible=True)
    window["-EVALUATE_MODEL-"].update(visible=True)
    window["-CONFUSION_MATRIX-"].update(visible=True)
    window["-TRAINING_GRAPHS-"].update(visible=True)

    # Update the scrollbar now that all buttons are visible
    window.refresh()
    window["-IMAGE_COLUMN-"].contents_changed()

    '''
    This loop is being continously waiting for user to interact with the application 
    event is what the identifes what the user clicked or changed
    values contains information into the GUI
    '''
    #GUI loop to render window
    while True:
        event, values = window.read()
        
        #Close the program when exit button is clicked 
        if event == gui.WIN_CLOSED or event == "-EXIT-":
            break
        
        # User Uploads an Image 
        elif event == "-IMAGE_INPUT-":

            filename = values["-IMAGE_INPUT-"]

            # Reset previous image selection
            image_path = None
            window["-IMAGE-"].update(data=blankImageData)
            window["-IMAGE_TEXT-"].update("")

            # Check whether an image was selected
            if not filename or not os.path.isfile(filename):
                window["-IMAGE_TEXT-"].update("No image has been selected.")
                continue

            try:
                # Open and prepare the image for display
                with Image.open(filename) as originalImage:
                    image = originalImage.convert("RGB")
                    image.thumbnail((350, 250))

                    # Convert image into data for GUI
                    buffer = io.BytesIO()
                    image.save(buffer, format="PNG")

                # Confirm TensorFlow/(model) can process the image
                loadImage(filename)

                # Display the image
                window["-IMAGE-"].update(data=buffer.getvalue())

                # Save the selected image path
                image_path = filename
                window["-IMAGE_TEXT-"].update("Image uploaded successfully.\n""Ready to scan.")

                # Update the scrollable window after adding an image
                window.refresh()
                window["-IMAGE_COLUMN-"].contents_changed()

            except Exception as error:
                gui.popup_error( "Unable to open image.",str(error))
                window["-IMAGE_TEXT-"].update("Please select a valid image.")


        # Scan Image 
        elif event == "-SCAN_BUTTON-":
            # Check whether an image is available did image get uploaded correctly
            
            if image_path is None: 
                gui.popup_error("No image is available to scan")
                window["-IMAGE_TEXT-"].update("Upload an image first.")
                continue

            # Check if the selected image still exists
            if not os.path.isfile(image_path):
                image_path = None
                window["-IMAGE-"].update(data=blankImageData)
                window["-IMAGE_TEXT-"].update("Please upload another image.")
                continue

            try:
                window["-IMAGE_TEXT-"].update("Running image through the model...")
                window.refresh()

                # Call the prediction function and predict the mushroom species
                resultsText = predictMushroom(model,image_path,classNames)

                # Display and retain prediction results
                window["-IMAGE_TEXT-"].update(resultsText)

            except Exception as error:
                gui.popup_error("Image classification failed.",str(error))

            '''
                The elif part of this code is working on prevent scanning without an image, 
                checks whether the image is existing
                Keeps the uploaded image visible after scanning, 
                where it display the prediction results to handle the classification errors
            '''


        # Clear Image
        #resets the image location, input field and preview prediction results
        elif event == "-CLEAR_IMAGE-":
            image_path = None
            window["-IMAGE_INPUT-"].update("")
            window["-IMAGE-"].update(data=blankImageData)
            window["-IMAGE_TEXT-"].update("Upload an image to begin.")

            # Update the scrollbar after removing the image
            window.refresh()
            window["-IMAGE_COLUMN-"].contents_changed()
    
        # Evaluate Model
            '''
                Evaluation function returns a dictionary that holds the 
                containing the metrics, report and confusion matrix. 
            '''
        elif event == "-EVALUATE_MODEL-":
            try:
                window["-TEST_RESULT_TEXT-"].update("Evaluating model...")
                window.refresh()

                # Calculate all model evaluation metrics
                evaluationResults = evaluateModel(model, testDataset, classNames)

                # Display evaluation results in the GUI
                window["-TEST_RESULT_TEXT-"].update(evaluationResults["text"])

            except Exception as error:
                evaluationResults = None
                gui.popup_error("Model evaluation failed.", str(error))
                window["-TEST_RESULT_TEXT-"].update("Model evaluation failed.")

        
        # Confusion martix 
        elif event == "-CONFUSION_MATRIX-":
            # Evaluation must be completed first
            if evaluationResults is None:
                gui.popup_error("No evaluation results are available.", "Please click EVALUATE MODEL first.")
                continue

            try:
                # Display the confusion matrix
                displayConfusionMatrix(evaluationResults["matrix"],classNames)

            #Error Handling 
            except Exception as error:
                gui.popup_error("Unable to display confusion matrix.", str(error))
        
        # Training Graphs
        elif event == "-TRAINING_GRAPHS-":
            if history is None:
                gui.popup_error("No training history is available.")
                continue

            try:
                # Display training and validation graphs stored in the history
                displayTrainingGraphs(history)

            except Exception as error:
                gui.popup_error("Unable to display training graphs.", str(error))

    '''
        Confusion Matrix and training Graphs are not calculating the graphs in this section they are
        calling the functions that are responible for creating the graphs.     
    '''

    # Close the GUI window
    window.close()

# How to clean and collect images that are in this section, this is reading images from your local dataset folder. 
# Helps to check if images are vaild and find duplicates and takes action. 
# Helps to clean data collect and prepocessing for using good data. 

'''
This function is responisble for the data collection and cleaning for the program. 
The Workflow of this part includes
Checks the mushroom species folder and checks if the file is an supported image, then will 
use error handling to check if the Pilow (PIL) and TensorFlow is able to read in image. 
(This is helping to make sure that image is in right formats and working), once has passed tests, 
check if there is already a identical file of the image. If yes, then skip the duplicate image, 
if no save the image path and label. 

Overall this is assigning a number for each species. 

Class label     Mushroom Species 

0 Aleuria aurantia
1 Amanita muscaria
2 Cantharellus cibarius
3 Coprinus comatus
4 Morchella esculenta
5 Trametes versicolor

*This uses hashs to check for duplicate images. 
'''

def scrapeDatabase():

    # Clear previous data to prevent duplicate entries
    imagePaths.clear()
    imageLabels.clear()

    # Check whether the dataset folder exists
    if not DATA_DIR.is_dir():
        raise FileNotFoundError("Dataset folder was not found")

    # Collect the mushroom species from folder names
    classNames = []

    for folder in DATA_DIR.iterdir():
        if folder.is_dir():
            classNames.append(folder.name)

    #Sort the mushroom data files alphabeticall because we have alot of A's
    classNames.sort()
   
    if len(classNames) < 2:
        raise ValueError("At least two mushroom species are required.")

    # Supported image file formats
    supportedFormats = {".png", ".jpg", ".jpeg", ".gif"}

    # Used to identify exact duplicate files Check for duplicates 
    seenImages = set()
    duplicateCount = 0
    invalidCount = 0

    # Go through every mushroom species folder
    for classIndex in range (len(classNames)):

        className = classNames[classIndex]
        classDirectory = DATA_DIR / className
        classCount = 0

        #Go through each image in the folder 
        #Note that iteridr is going through 1 by 1 
        for imagePath in sorted(classDirectory.iterdir()):

            # Ignore unsupported files
            if not imagePath.is_file():
                continue

            # Make image name readable 
            if imagePath.suffix.lower() not in supportedFormats:
                continue

            try:
                # Error Handling 
                # Check whether the image can be opened
                with Image.open(imagePath) as image:
                    image.verify()

                # Confirm that TensorFlow can decode image and read it in 
                loadImage(str(imagePath), classIndex)

                # Create a unique hash of the file contents
                # This used to help prevent dupliacates 
                imageBytes = imagePath.read_bytes()
                imageHash = hashlib.sha256(imageBytes).hexdigest()

                # Skip duplicate images
                if imageHash in seenImages:
                    duplicateCount += 1
                    continue

                #Store the hash of vaild image
                seenImages.add(imageHash)

                # Save valid image and corresponding label
                # example Mush.PNG class 1 
                imagePaths.append(str(imagePath))
                imageLabels.append(classIndex)
                classCount += 1

            except Exception as error:
                invalidCount += 1
                print("Invalid image; skipped:", imagePath)
                print(error)

        # Display number of valid images for each species
        print(className, ":", classCount, "vaild images")

        # Each species needs at least three images
        #THis part is checking the dataset and error handling 
        #if there is enough images to run the program 
        if classCount < 3:
            raise ValueError(className + "has too few images.")

        if classCount < 20:
            print("Limited images for", className)

    #Display the result of the dataset of all the images
    #this will appear in the terimal for dataset verification and 
    # correctness of upload and read in 
    print("\nDATASET SUMMARY")
    print("Image Count:", len(imagePaths))
    print("Class Count:", len(classNames))
    print("Duplicates Removed:", duplicateCount)
    print("Invalid Images Removed:", invalidCount)

    return classNames


# Split the mushroom dataset into training, validation and testing
'''
This area is needed for dataset as scikit only seperates data into 2 groups (80%, 20%)
to use this program with validation we have to have 3 splits to make this work
therefore, for validation only the data is split into 70% training and 30% temporay data. 
Where the temporay data is then split in half. 
'''

def splitDatabase(classNames):

    # First split:
    # 70% training and 30% temporary data
    trainPaths, tempPaths, trainLabels, tempLabels = train_test_split(
        imagePaths,
        imageLabels,
        test_size=VALIDATION_SIZE + TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=imageLabels
    )

    # Second split:
    # Divide the remaining 30% into validation and testing
    #stratify is used to maintin the a similar proportion of each mushroom species in all datasets. 
    # 300 images per species
    valPaths, testPaths, valLabels, testLabels = train_test_split(
        tempPaths,
        tempLabels,
        test_size=TEST_SIZE / (VALIDATION_SIZE + TEST_SIZE),
        random_state=RANDOM_STATE,
        stratify=tempLabels
    )

    # Make sure images do not overlap between datasets
    assert set(trainPaths).isdisjoint(valPaths)
    assert set(trainPaths).isdisjoint(testPaths)
    assert set(valPaths).isdisjoint(testPaths)

    # Display dataset information this is showing the sizes of the splits to check if working correctly
    print("\nDATASET SPLIT")
    print("----------------------------------------")
    print("Training Count:", len(trainPaths))
    print("Validation Count:", len(valPaths))
    print("Testing Count:", len(testPaths))

    # Display image counts for each mushroom species
    print("\nIMAGES PER SPECIES")

    #Show the number of images for each species
    for index in range(len(classNames)):

        print("\n", classNames[index])
        print("Training:", trainLabels.count(index))
        print("Validation:", valLabels.count(index))
        print("Testing:", testLabels.count(index))

    # Return the paths and labels for all three datasets
    return (trainPaths, valPaths, testPaths, trainLabels, valLabels, testLabels)


#Loading in the image and making the size of the image readable/consisitent 
def loadImage (path, label=None):
        image = tf.io.read_file(path) #Read in image file

        # Channels for RGB, expand_animations is only there in case an animated (gif) file winds up in the set somehow.
        image = tf.image.decode_image(image, channels=3,expand_animations=False)
        #This statment is TensorFlow speific  

        #Specify the expected image shape 
        image.set_shape([None, None, 3])

        #Makes the sizing of image to 224 by 224 and make it readable 
        image = tf.image.resize(image,IMAGE_SIZE)

        #Normalizes pixels from 0-255 to [-1,1]. This is MoblieNetv2 needed
        image=tf.keras.applications.mobilenet_v2.preprocess_input(image)
        return image, label

#Take the images paths and labels and creates a dataset that TensorFlow can use for boht training or evaluation
def makeDataset(paths, labels, augment=False, shuffle=False):
    
    #Prevent a empty dataset from being created, check if have images 
    if len(paths) == 0:
        raise ValueError ("Dataset is empty")

    # Convert paths and labels into a TensorFlow dataset *Make TensorFlow Dataset
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    #Put images into random order each time so not memorizing pattern
    if shuffle:
        dataset=dataset.shuffle(len(paths), seed=RANDOM_STATE)

    #Loads the images into the dataset in parallel (preprocess images)
    dataset=dataset.map(loadImage,num_parallel_calls=tf.data.AUTOTUNE)

    #Alters the images a little to help prevent overfitting. 
    if augment: 
        augmentation=tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.10),
        ])

        def augmentImage(image, label):
            image = augmentation(image, training=True)
            return image, label

        dataset = dataset.map(
            augmentImage,
            num_parallel_calls=tf.data.AUTOTUNE
        )

    # Group images into batches
    dataset = dataset.batch(BATCH_SIZE)

    # Prepare the next batch
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset
      

''' This part is building and trianing the AI 

    Working with the pretrained model, and adapting it to the mushroom classifiction, 
    this is being done instead of training an entire neural network from scratch. 
    MobileNetV2, to extract image features and tarin layers to classify mushrooms
'''

def makeModel(trainDataset, classNames, valDataset):
    #Load in Pretrained MoblieNetV2 Model *Must have this 
    baseModel=tf.keras.applications.MobileNetV2(
        input_shape=(224,224,3),
        include_top=False,
        weights="imagenet",
    )

    #Freeze the pertrained layers 
    # This is a MoblieNetV2 layer that presvents the model MoblieNetV2 from 
    # chaning the weights from being changed during training. 
    # This model is using perviously learned features while training the new classifcation layer. 
    baseModel.trainable=False

    #Create the mushroom classification model 
    # Sequential is working layer by layer to output its next layer
    model = tf.keras.Sequential([
        baseModel,
        tf.keras.layers.GlobalAveragePooling2D(), #reduce extracted image features
        tf.keras.layers.Dropout(0.25), #prevents overfitting 
        #one output for each mushroom species 
        tf.keras.layers.Dense(len(classNames), activation="softmax"),
    ])

    #How the model learns 
    # Adam is updating the trainable model weights
    # Leanring rate conrtorls the size of weight updates
    # SparesCategroical.... Measures the classificaition erros using integer labels
    # Accuracy Measurement fo the proportion of correct predictions
    # loss function tells model how incorrect predctions where. 
    model.compile(
        #optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        optimizer = "adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    #Vaildation of the Model 
     # Stop training when validation loss stops improving
     # Also a MoblieNetV2 that is happening to prevent 
    earlyStopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    # Train the model using training and validation data
    history = model.fit(
        trainDataset,
        validation_data=valDataset,
        epochs=EPOCHS,
        callbacks=[earlyStopping],
        verbose=1
    )

    # Return the trained model and training history
    return model, history

''' Function compares the actual mushroom species against the species predicted by the model
    marco is used to help with perseision anc calculates the mushroom materic separetly for each mushroom species
    and then average those siz results, which gives each mushroom species equal importion regradless of how many images it contains. 
'''
#Adding in Validation Metrics systmes 
def evaluateModel(model, testDataset, classNames):

    # Store actual and predicted mushroom labels *Collecting the predictions
    # Ex: image name      actual label 0     predicted label 0     result correct
    actualLabels = []
    predictedLabels = []

    # Calculate test loss and accuracy of model
    testLoss, testAccuracy = model.evaluate(testDataset, verbose=0)

    # Go through each batch of testing images
    for images, labels in testDataset:

        # Predict the species of each image
        predictions = model.predict(images,verbose=0)

        # Get the class with the highest probability *Find the most likely class for each image
        predictedClasses = np.argmax(predictions, axis=1)

        # Store actual and predicted classes *Store correct answers
        actualLabels.extend(labels.numpy())
        predictedLabels.extend(predictedClasses) #Stores the model answers

    # Include every mushroom species
    classIDs = list(range(len(classNames)))

    # Calculate accuracy (overall model performance)
    accuracy = accuracy_score(actualLabels, predictedLabels)

    # Calculate precision (How reliable a species prediction is)
    precision = precision_score(
        actualLabels,
        predictedLabels,
        labels=classIDs,
        average="macro",
        zero_division=0
    )

    # Calculate recall (How well model identifes a particular species)
    recall = recall_score(
        actualLabels,
        predictedLabels,
        labels=classIDs,
        average="macro",
        zero_division=0
    )

    # Calculate F1 score (balanced classifcation perfromance)
    f1 = f1_score(
        actualLabels,
        predictedLabels,
        labels=classIDs,
        average="macro",
        zero_division=0
    )

    # Generate a report for each mushroom species
    report = classification_report(
        actualLabels,
        predictedLabels,
        labels=classIDs,
        target_names=classNames,
        zero_division=0
    )

    # Create the confusion matrix
    matrix = confusion_matrix(
        actualLabels,
        predictedLabels,
        labels=classIDs
    )

    # Format the evaluation results helps to make it readable
    resultsText = (
        "MOBILENETV2 MODEL EVALUATION\n"
        "====================================\n\n"

        f"Testing Images: {len(actualLabels)}\n"
        f"Test Loss: {testLoss:.4f}\n"
        f"Test Accuracy: {accuracy:.2%}\n"
        f"Macro Precision: {precision:.2%}\n"
        f"Macro Recall: {recall:.2%}\n"
        f"Macro F1 Score: {f1:.2%}\n\n"

        "CLASSIFICATION REPORT\n"
        "====================================\n\n"

        f"{report}"
    )

    # Display the results in the VS Code terminal
    print(resultsText)

    '''This area of code is saving, opening, reading and writing files to be saved inside of data folders as items are need'''

    # Save the results for the final report
    with open(
        EVALUATION_DIR / "model_results.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(resultsText)

    # Return evaluation information in summary list 
    return {
        "loss": float(testLoss),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "report": report,
        "matrix": matrix,
        "text": resultsText
    }

#Confusion Matix creation to part you can see it 
# IN reprot talk about the strength and weaknesss of the model 
def displayConfusionMatrix(matrix, classNames):

    # Create the graph sizing 
    fig, ax = plt.subplots(figsize=(10, 8))

    # Create confusion matrix visualization
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=classNames)

    # Plot the confusion matrix
    display.plot(cmap="Blues", ax=ax, xticks_rotation=45, values_format="d")

    # Add graph labels
    ax.set_title("MobileNetV2 Mushroom Confusion Matrix")
    ax.set_xlabel("Predicted Mushroom Species")
    ax.set_ylabel("Actual Mushroom Species")

    # Prevent labels from being cut off
    fig.tight_layout()

    # Save the graph
    fig.savefig(EVALUATION_DIR / "confusion_matrix.png", dpi=300, bbox_inches="tight")

    plt.show() #Display the graph
    plt.close(fig) # Close the figure after displaying it


#Output the graphs based on the modle training 
# This area will display the graphs when button it clicked in GUI
# This will help to read and understand what is happening with the data
def displayTrainingGraphs(history):

    # Get the training histroy
    historyData = history.history

    # Determine how many epochs were completed
    epochs = range(1, len(historyData["accuracy"]) + 1)

    # Accuray Graph create it size and items 
    fig1, ax1 = plt.subplots(figsize=(8, 5))

    #ax1.plot(epochs, historyData["accuracy"], label="Training Accuracy")
    #ax1.plot(epochs, historyData["val_accuracy"], label="Validation Accuracy")

    ax1.scatter(epochs, historyData["accuracy"], label="Training Accuracy", color="blue", s=80)
    ax1.scatter(epochs, historyData["val_accuracy"], label="Validation Accuracy", color="orange", s=80)

    ax1.set_xticks(list(epochs))

    #Changes above here 

    ax1.set_title("MobileNetV2 Training and Validation Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")

    ax1.legend()
    ax1.grid(True)

    fig1.tight_layout()

    # Save accuracy graph
    fig1.savefig(EVALUATION_DIR / "model_accuracy.png", dpi=300, bbox_inches="tight")

    # loss Graph
    fig2, ax2 = plt.subplots(figsize=(8, 5))

    #Changes here 
    ax2.scatter(epochs, historyData["loss"], label="Training Loss", color="blue", s=80)
    ax2.scatter(epochs, historyData["val_loss"], label="Validation Loss", color="orange", s=80)

    ax2.set_xticks(list(epochs))
    
    ax2.set_title("MobileNetV2 Training and Validation Loss")

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")

    ax2.legend()
    ax2.grid(True)

    fig2.tight_layout()

    # Save loss graph
    fig2.savefig(EVALUATION_DIR / "model_loss.png", dpi=300, bbox_inches="tight")

    # Display both graphs
    plt.show()

    plt.close(fig1)
    plt.close(fig2)


#Individual mushroom prediction 
def predictMushroom(model, imagePath, classNames):

    # Prepare the uploaded image
    convertedImage, label = loadImage(imagePath)

    # Create a batch containing one image
    convertedImage = tf.expand_dims(convertedImage, axis=0)

    # Predict the mushroom species
    predictions = model.predict(convertedImage, verbose=0)

    # Get the predictions for the first image
    prediction = predictions[0]

    # Sort the predictions from lowest to highest
    sortedIndices = np.argsort(prediction)

    # Reverse the order
    sortedIndices = np.flip(sortedIndices)

    # Select the three highest predictions
    topIndices = sortedIndices[:3]

    # Create the results message
    resultsText = "MUSHROOM CLASSIFICATION RESULTS\n\n"

    rank = 1

    for index in topIndices:

        name = classNames[index]
        confidence = prediction[index]

        resultsText += f"{rank}. {name}\n"
        resultsText += f"Confidence: {confidence:.2%}\n\n"

        rank += 1

    return resultsText

#Save the trained model and training information
'''This part of the model is saving the 3 files of data so they can be reviewed at later times 
mushroom_model.keras works with trained nueral network and trained weights
class_names.json stoes mushroom species in same order as model output
training_history.json stores training and vaildation accruacy, loss of each epoch. 
'''
def saveModel(model, history, classNames):

    # Save the trained MobileNetV2 model
    model.save(MODEL_DIR / "mushroom_model.keras")

    # Save species names in the correct order
    with open(
        MODEL_DIR / "class_names.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(classNames,file,indent=4)

   # Create an empty dictionary for the training history
    historyData = {}

    # Go through each training metric
    for key, values in history.history.items():

        convertedValues = []

        # Convert each value into a normal float
        for value in values:
            convertedValues.append(float(value))

        # Store the converted values
        historyData[key] = convertedValues

    # Save training history into files 
    with open(
        MODEL_DIR / "training_history.json","w",
        encoding="utf-8") as file:
        json.dump(historyData,file,indent=4)

    print("Model saved successfully.")

#Make it appear on the screen and connects all GUI functions 
screen()
