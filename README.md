# **Enki: AI-Assistant for Archaeological Discoveries**  

# ENKI THE GUIDE

**ENKI** —named after the Sumerian deity of knowledge, Enki (𒀭𒂗𒆤)—is an open-source deep learning framework designed to **detect and analyze archaeological sites** through **computer vision** and **remote sensing**. By leveraging satellite imagery, GIS data, and advanced deep learning models, Enki helps researchers uncover hidden ancient landscapes with unprecedented precision. Enki is an open-source deep learning workflow for the semi-automatic identification of archaeological mounds and tells in the Ancient Near Eastern regions from RGB satellite imagery. 

The project provides datasets, scripts, trained models, and GIS-ready procedures that allow users to:

1. understand how the training data were collected;
2. download the open datasets and model;
3. train a new model on their own hardware;
4. validate model performance on unseen images;
5. test ENKI on a custom archaeological or landscape sample;
6. export prediction results and map them in QGIS.

ENKI was developed as a lightweight and reproducible AI assistant for archaeological remote sensing, with particular attention to low-cost research environments and standard laboratory hardware.

---

## 1. Project overview

ENKI was designed to identify archaeological tells and mound-like anthropogenic features in arid and semi-arid landscapes, especially in Mesopotamian and Ancient Near Eastern contexts.

The model was trained using RGB satellite imagery extracted from Google Satellite and Bing Satellite through the **QGIS Atlas** tool. The extraction process was based on coordinates from the **Ancient Near East Project** of Uppsala University.

The current public model, `enki0_0.keras`, performs **binary classification**:

- `positive`: image likely containing a tell or mound-like archaeological feature;
- `negative`: image without visible relevant archaeological features.

The released version is intended as a reproducible research workflow and as a practical tool for preliminary archaeological prospection.

---

## 2. Dataset creation workflow

The ENKI dataset was created through a multi-phase geospatial workflow.

### 2.1 Source coordinates

The starting point was a gazetteer of known archaeological sites from the Ancient Near East Project. These coordinates were imported into QGIS and used as spatial anchors for satellite image extraction.

### 2.2 Image extraction with QGIS Atlas

Using the QGIS Atlas tool, satellite images were exported as fixed-size RGB images. The workflow included:

- centred images, where the known tell was positioned in the middle of the frame;
- non-centred images, where the tell appeared only partially or off-centre;
- images extracted from both Google Satellite and Bing Satellite;
- images representing different landscape and land-use contexts.

The standard image unit adopted by ENKI is based on a **350 × 350 m spatial cell**, converted into normalized image inputs for the deep learning model.

### 2.3 Dataset enrichment

To improve generalization, the dataset was progressively enriched through several iterations:

- **Version 0**: centred Google Satellite RGB images;
- **Version 1**: centred Bing Satellite RGB images added;
- **Version 2**: off-centred tells introduced;
- **Version 3**: grayscale-masked images added to emphasize mound morphology;
- **Version 4**: desaturated RGB images added to simulate historical or lower-colour imagery.

This process allowed the model to learn not only ideal centred examples, but also partial, disturbed, desaturated, and environmentally variable mound signatures.

---

## 3. Available data

The published dataset includes more than **21,500 labelled images**, divided into positive and negative samples.

Additional datasets are provided for:

- validation;
- testing;
- independent evaluation;
- future model improvement.

The dataset includes images from different environmental and land-use contexts, such as:

- agricultural areas;
- urban and peri-urban areas;
- desert and bare soil;
- dry and arable lands;
- humid or water-related contexts;
- masked images;
- desaturated RGB images.

The dataset is openly available on Zenodo.

## 📂 **Datasets & Acknowledgments**  
Enki is trained on high-quality satellite and aerial imagery datasets, including:  
- 🔗 **[Enki Datasets on Zenodo](https://doi.org/10.5281/zenodo.14950564)**  
- 🏺 **[Ancient Near East (ANE) Project](https://zenodo.org/records/6384045)** *(CC-BY-SA 4.0)*  

These datasets provide a robust foundation for machine learning applications in archaeology, enhancing our ability to analyze vast landscapes.

---

## **Get Involved**  
I welcome contributions, feedback, and collaborations! Whether you're an AI researcher, archaeologist, or GIS expert, your input can help improve Enki’s models and expand its capabilities.

Have questions? Open an [issue](https://github.com/archeorosati/enki/issues) or start a discussion!

---
**License**: GPL-3.0  
**Author**: Paolo Rosati
**Status**: 🚧 *Under active development*
## 4. Repository structure

The current ENKI repository is organized as follows:

```text ENKI/ │ ├── model_enki/ │   ├── enki0_0.keras │   └── use_the_model.md │ ├── normalization_enki/ │   └── 0_normalization_enki.py │ ├── training_enki/ │   ├── 1_install_dependencies.py │   ├── 2_training_data_download.py │   ├── 3_train_enki.py │   ├── config_resume.yaml │   └── recomendation_win_linux.md │ ├── validate_enki/ │   ├── 4_validation_data_download.py │   └── 5_validate_enki.py │ ├── test_enki/ │   ├── 6_test_data_download.py │   └── 7_test_enki.py │ ├── LICENSE └── README.md 
```
---

## 5. Downloading the dataset and model

To use ENKI, download:

1. the labelled image dataset from Zenodo;
2. the validation and test datasets;
3. the trained model enki0_0.keras;
4. the Python scripts from this GitHub repository.

The ENKI dataset is available on Zenodo:

- ENKI Dataset on Zenodo

The repository can be cloned with:

bash git clone https://github.com/archeorosati/enki.git cd enki 

The trained model is stored in:

text model_enki/enki0_0.keras 

The main workflow scripts are organized into dedicated folders:

text normalization_enki/ training_enki/ validate_enki/ test_enki/ model_enki/ 

---

## 6. Training your own model

Users can train their own ENKI model using the labelled dataset or a customized dataset prepared for another region.

The training workflow is based on:

- TensorFlow / Keras;
- EfficientNetB0 architecture;
- binary classification;
- RGB image inputs;
- normalized pixel values;
- supervised learning.

The original ENKI training was carried out using standard hardware, including an Apple MacBook Air M2 with 8 GB RAM. The workflow was therefore designed to remain lightweight and accessible.

Before training, install the required dependencies:

bash python training_enki/1_install_dependencies.py 

Then download or prepare the training dataset:

bash python training_enki/2_training_data_download.py 

To launch the training phase:

bash python training_enki/3_train_enki.py 

The training configuration can be managed through:

text training_enki/config_resume.yaml 

Typical configurable parameters include:

python IMAGE_SIZE = (350, 350) BATCH_SIZE = 128 EPOCHS = 15 

Users may modify:

- number of epochs;
- batch size;
- learning rate;
- early stopping;
- fine-tuning strategy;
- dataset path;
- model output name.

The training process produces a .keras model that can be reused for validation and testing.

---

## 7. Validation workflow

After training, the model should be validated on unseen images.

The validation workflow:

1. loads the trained .keras model;
2. imports the validation dataset;
3. normalizes image values using rescale=1./255;
4. generates predictions;
5. compares predictions with ground-truth labels;
6. calculates performance metrics.

To download or prepare the validation dataset:

bash python validate_enki/4_validation_data_download.py 

To validate the model:

bash python validate_enki/5_validate_enki.py 

Suggested metrics include:

- accuracy;
- precision;
- recall;
- F1-score;
- confusion matrix;
- classification report.

In the published ENKI experiment, the final validation phase achieved:

text Validation loss: 0.098 Validation accuracy: 96.16% 

These results indicate strong generalization on unseen archaeological imagery.

---

## 8. Testing ENKI on a custom sample

Users do not need to repeat the full training workflow in order to test a new area.

To classify a custom sample, users can load the pre-trained model:

text model_enki/enki0_0.keras 

Instructions for using the trained model are available in:

text model_enki/use_the_model.md 

To download or prepare the test dataset:

bash python test_enki/6_test_data_download.py 

To run ENKI on a test sample:

bash python test_enki/7_test_enki.py 

The input folder should contain image tiles extracted from the target area.

Recommended workflow:

1. create a regular grid in QGIS;
2. use cells of approximately 350 × 350 m;
3. assign a unique ID to each grid cell;
4. export one .jpg image per grid cell using QGIS Atlas;
5. ensure that each image filename corresponds to the grid cell ID;
6. run ENKI classification on the image folder.

---

## 9. GIS workflow for spatial interpretation

ENKI outputs a .csv file containing prediction results.

A typical output table contains:

csv id,class_percentage 00001,99.8 00002,12.4 00003,98.9 

The id field must correspond to the ID of the original vector grid used in QGIS.

To map ENKI results:

1. open the original grid in QGIS;
2. import the ENKI .csv output;
3. perform a left join between the grid and the CSV using the shared ID field;
4. symbolize the grid by class_percentage;
5. filter high-confidence candidates.

Example threshold:

text class_percentage >= 99 

This allows users to visualize possible archaeological candidates directly in a GIS environment and to analyse spatial clusters, landscape patterns, and areas requiring further inspection.

---

## 10. Test case results

In a recent test phase, ENKI was applied to a previously unseen area between Syria and Iraq, mainly along the western bank of the Tigris River.

The workflow included a preliminary geomorphological filtering phase to exclude mountain areas and reduce false positives.

Main results:

text Original potential cells: 20,408 Excluded by geomorphological filtering: 6,291 Analysed cells: 14,117 High-confidence candidates: 1,744 Search-space reduction: 91.45% Known ANE POIs in the area: 41 Known POIs detected by ENKI: 38 Detection rate of known POIs: 92.7% 

The remaining three known sites contained cells with confidence values in the 98% range, slightly below the conservative threshold adopted for the study.

These results show that ENKI can substantially reduce the area requiring archaeological inspection while retaining a high percentage of known archaeological sites.

---

## 11. Limits of the current release

The current release has some methodological limits:

- it performs binary classification only;
- it uses RGB satellite imagery only;
- it was trained mainly on tell and mound-like features;
- it may produce false positives in modern anthropogenic contexts;
- it requires archaeological interpretation of the results;
- it does not replace field survey or expert visual assessment.

False positives may include:

- modern buildings;
- industrial areas;
- construction sites;
- quarries;
- roads and infrastructure;
- geomorphological features resembling mounds.

These cases are useful for improving future versions of the negative training dataset.

---

## 12. Future developments

Future ENKI development will focus on:

- expanding the validation dataset;
- improving the negative dataset with false-positive examples;
- testing additional regions;
- integrating historical satellite imagery;
- experimenting with multispectral and SAR data;
- developing multi-class classification;
- improving GIS integration;
- supporting collaborative archaeological validation.

---

## 13. Citation

If you use ENKI, please cite:

text Rosati, P. 2025. ENKI: An AI Assistant for Semi-Automatically Identifying Archaeological Mounds in the Ancient Near Eastern Regions. 

Dataset:

text Rosati, P. 2025. ENKI Dataset. Zenodo. DOI: https://doi.org/10.5281/zenodo.14950564 

Code and model:

text Rosati, P. 2025. ENKI GitHub Repository. https://github.com/archeorosati/enki 

---

## 14. License

The ENKI scripts and models are released under the GPL-3.0 license.

The dataset is released under an open license. Please check the Zenodo record for the specific dataset license.

---

## 15. Collaboration

ENKI is an open and experimental research project.

Researchers, archaeologists, GIS specialists, and remote sensing experts are welcome to:

- test the model on new regions;
- report errors and false positives;
- improve the dataset;
- validate results;
- propose methodological refinements;
- contribute to future releases.

For collaboration, please open an issue or contact the author.

---

## 16. Author

Paolo Rosati  
Independent Researcher at SITAR and ICA  
Email: archeorosati@gmail.com
