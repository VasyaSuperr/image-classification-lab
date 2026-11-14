#pragma once

#include "active_model.h"
#include "dataset_panel.h"
#include "image_panel.h"
#include "network_comparison.h"
#include "texture.h"
#include "training_panel.h"

#include "ic/cnn.h"
#include "ic/explain.h"
#include "ic/reference.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace gui {

// Walks one image through the active model step by step, one page per step: the image,
// its preparation, the numbers it becomes, the features, then the classifier's own
// stages and the answer. Every page shows real values from this image and this model.
// An image open in the Image panel is the one analysed; otherwise one the model never
// trained on, from the last run's held-out rows.
class ExplainPanel {
public:
    ExplainPanel(const DatasetPanel& dataset_panel, const TrainingPanel& training_panel,
                 const ActiveModel& active_model, const ImagePanel& image_panel);

    void Draw();

private:
    enum class Source { kHeldOut, kLoaded };

    struct Page {
        ic::Text title;
        std::function<void()> draw;
    };

    // Image and state ------------------------------------------------------------
    void DrawSource();
    void Refresh();
    void Rebuild();
    std::vector<std::size_t> Candidates(bool* held_out) const;
    bool ModelIsFromLastRun() const;
    // False when a model loaded from disk knows other classes than the open dataset
    // (an MNIST model with CIFAR-10 open): its labels then mean nothing for these images.
    bool ClassesMatchDataset() const;
    // The features of the rows the model trained on (the whole dataset for a model loaded
    // from disk), to show what a mean, a spread or a tree's counts were computed from.
    // Built once per model and dataset, not per image.
    void BuildTrainingRows();
    ic::PreprocessSpec CurrentSpec() const;
    const char* ClassName(int label) const;

    // Pages ------------------------------------------------------------------------
    void BuildPages();
    void DrawStepBar();
    void DrawNavigation();

    // Common pages, in explain_panel.cpp.
    void PageImage();
    void PagePreparation();
    void PageNumbers();
    void PageRaw();
    // The same steps in the simple layout, in explain_simple_intro.cpp; each keeps the
    // detailed page under Details.
    void PageImageSimple();
    void PagePreparationSimple();
    void PageRawSimple();
    void PageVectorSimple();
    void PageHistogramPixelSimple();
    void PageHistogramCountSimple();
    void PageHistogramLostSimple();
    // HOG, in explain_hog.cpp: one pixel's edge, one cell's directions, one block's
    // normalisation and the whole list, each on a place the user picks with the mouse.
    void BuildHog();
    void SelectHogPixel(int x, int y);
    void SelectHogCell(int cell_x, int cell_y);
    void PageHogEdges();
    void PageHogCells();
    void PageHogBlocks();
    void DrawHogList();
    // The same three steps in the simple layout, in explain_simple_features.cpp; each keeps
    // the detailed page above under Details.
    void PageHogSimpleEdges();
    void PageHogSimpleCells();
    void PageHogSimpleBlocks();
    void PageHogSimpleVector();

    // Colour histogram, in explain_histogram.cpp: one pixel into its range, the count of
    // all of them, and what the count cannot see.
    void BuildHistogram();
    void PageHistogramPixel();
    void PageHistogramCount();
    void PageHistogramLost();

    // PCA, in explain_pca.cpp: the average and the directions it learned, one amount
    // worked out, and the image built back from the amounts.
    void BuildPca();
    void PagePcaLearned();
    void PagePcaAmount();
    void PagePcaRebuild();
    void PcaNotFitted();
    void PagePcaSimplePatterns();
    void PagePcaSimpleAmounts();
    void PagePcaSimpleRebuild();
    void PageVector();
    void PageNoModel();

    // Classical classifiers, in explain_decision.cpp.
    void BuildDecision();
    // What the features keep of an image, drawn, in explain_fingerprint.cpp.
    const char* FingerprintName() const;
    const char* FingerprintSentence() const;
    const char* FingerprintNumber() const;  // what one of its numbers is, in a few words
    // picture: the image itself, drawn faintly under HOG's strokes.
    void DrawFingerprint(const char* id, const std::vector<float>& features, const Texture* rebuilt, float side, const ImVec4& colour,
                         const Texture* picture = nullptr);
    void DrawFingerprintDifference(const char* id, const std::vector<float>& yours, const std::vector<float>& theirs, float side,
                                   const ImVec4& your_colour, const ImVec4& their_colour);

    // k-NN, in explain_knn.cpp, in the simple layout.
    void BuildKnn(const ic::KnnClassifier& knn);
    void PageKnnDistance();
    void PageKnnNeighbours();
    void PageKnnVote();
    void PageCentroids();
    void PageCentroidWorked();
    void PageCentroidDistances();
    // The distance between this image's features and another vector, written out with the
    // formula of the metric and its largest terms.
    void DrawDistanceWorked(const float* other, ic::DistanceMetric metric);
    // The same distance as one number, to check against the model's.
    double DistanceOf(const float* other, ic::DistanceMetric metric) const;
    void DrawFeatureMap(const char* id, const std::vector<std::size_t>& features, float side,
                        int highlight);

    // The number of the list that comes from pixel x, y and weighs most by importance: one
    // of a colour pixel's three, or of the HOG bins of the blocks around it.
    std::optional<std::size_t> FeatureAt(int x, int y, const std::vector<float>& importance) const;
    // A picture on which a click or a drag picks a number (see FeatureAt), with the
    // picked number's place framed.
    void FeaturePicker(const char* id, const Texture& texture, const ic::Image& image, float side,
                       const std::vector<float>& importance, std::size_t* feature);

    // Softmax regression and the linear SVM, in explain_linear.cpp: the weights, weight
    // times value at every place, the scores, and the answer.
    void BuildLinear();
    // A class's weights for a picture, with the places that never vary in training set to
    // zero (see the definition).
    std::vector<float> VisibleWeights(std::vector<float> weights) const;
    void SetLinearClass(int label);
    void LinearClassPicker();
    void PageLinearWeights();
    void PageLinearProducts();
    void PageLinearScores();
    void PageLinearAnswer();
    // Scores to probabilities written out, checked against the model's when given.
    void SoftmaxWorked(const std::vector<float>& logits, const std::vector<float>* model_probabilities);

    // The decision tree and the random forest, in explain_tree.cpp: the path, every
    // question with why it was chosen, the leaf; the forest's votes, one of its trees and
    // the average of their leaves.
    void BuildTree();
    void DrawPathTable(const char* id, const std::vector<ic::TreeStep>& path, int* clicked);
    // counted: tree_counts_ belongs to this tree, so images per group can be shown.
    void DrawQuestion(const ic::DecisionTreeClassifier& tree, const std::vector<ic::TreeStep>& path, std::size_t step,
                      bool counted);
    void DrawLeaf(const ic::DecisionTreeClassifier& tree, const std::vector<ic::TreeStep>& path);
    void PageTreePath(const ic::DecisionTreeClassifier& tree);
    void PageTreeQuestion(std::size_t step, const ic::DecisionTreeClassifier& tree);
    void PageTreeLeaf(const ic::DecisionTreeClassifier& tree);
    void PageForestVotes();
    void PageForestTree();
    void PageForestAverage();

    // Every classifier in the simple layout, in explain_simple_models.cpp: one sentence,
    // big pictures and one result per step, the detailed page under Details.
    void ValueBars(const char* id, const std::vector<float>& values, bool percent);
    void AnswerLine();
    std::string QuestionWords(const ic::TreeStep& step) const;
    void PageCentroidsSimple();
    void PageCentroidCompareSimple();
    void PageCentroidNearestSimple();
    void PageBayesLearnedSimple();
    void PageBayesTermSimple();
    void PageBayesEvidenceSimple();
    void PageBayesScoresSimple();
    void PageLinearWeightsSimple();
    void PageLinearProductsSimple();
    void PageLinearScoresSimple();
    void PageLinearAnswerSimple();
    void PageTreePathSimple(const ic::DecisionTreeClassifier& tree);
    void PageTreeQuestionSimple(std::size_t step, const ic::DecisionTreeClassifier& tree);
    void PageTreeLeafSimple(const ic::DecisionTreeClassifier& tree);
    void PageForestVotesSimple();
    void PageForestTreeSimple();
    void PageForestAverageSimple();
    void PageMlpShapeSimple();
    void PageMlpNeuronSimple();
    void PageMlpOutputSimple();
    void PageMlpProbabilitiesSimple();
    void PageCnnShapeSimple();
    void PageCnnFilterSimple();
    void PageCnnFirstMapsSimple();
    void PageCnnPoolingSimple();
    void PageCnnSecondMapsSimple();
    void PageCnnDenseSimple();
    void PageCnnProbabilitiesSimple();

    // Naive Bayes, in explain_bayes.cpp: the mean and spread it learned for one number,
    // that number's term worked out, the evidence of all numbers, and the scores. The
    // number followed is picked with the mouse; the winner is compared with a class the
    // user can change.
    void BuildBayes();
    void SetBayesOther(int label);
    void BayesClassPicker();
    void BayesFeaturePicker(const char* id, const Texture& texture, const ic::Image& image, float side);
    void BayesFeatureList(const char* id);
    void PageBayesLearned();
    void PageBayesTerm();
    void PageBayesEvidence();
    void PageBayesScores();

    // Networks, the answer and backpropagation, in explain_network.cpp.
    void BuildNetwork();
    void PageMlpShape();
    void DrawMlpTable();
    void DrawMlpDiagram();
    void PageMlpNeuron();
    void PageMlpOutput();
    void PageMlpProbabilities();
    // Every class's score as a row with a bar, highest first.
    void ScoreTable(const char* id, const std::vector<float>& scores);
    void PageCnnShape();
    void PageCnnFilter();
    void PageCnnFirstMaps();
    void PageCnnPooling();
    void PageCnnSecondMaps();
    void PageCnnDense();
    void PageCnnProbabilities();
    void PageAnswer();
    void PageBackprop();

    // MLP against CNN on this picture moved sideways, in explain_shift.cpp; both networks
    // are trained for the comparison, see NetworkComparison.
    void BuildShiftBase();
    void BuildShiftMoved();
    void PageShift();
    void DrawShiftCurves(float width, float height);
    void TakeSteps(int count);
    void ResetSteps();
    void UploadFilterGradients();

    const DatasetPanel& dataset_;
    const TrainingPanel& training_;
    const ActiveModel& active_;
    const ImagePanel& image_panel_;

    Source source_ = Source::kHeldOut;
    bool mistakes_only_ = false;
    std::size_t position_ = 0;
    int seen_image_version_ = 0;  // a newly opened image takes over the panel

    std::vector<Page> pages_;
    int page_ = 0;
    int shown_page_ = -1;

    // What the pages were built for; any change rebuilds them.
    const void* built_model_ = nullptr;
    const void* built_dataset_ = nullptr;
    std::size_t built_row_ = static_cast<std::size_t>(-1);
    int built_version_ = -1;
    Source built_source_ = Source::kHeldOut;
    bool built_mistakes_only_ = false;
    int built_feature_ = -1;

    // The image and everything derived from it.
    bool has_image_ = false;
    std::size_t row_ = 0;
    int true_label_ = -1;
    bool held_out_ = false;
    std::string image_name_;
    ic::Image input_;
    ic::Image prepared_;
    ic::PreprocessSpec spec_;
    std::optional<ic::FeatureKind> kind_;
    std::shared_ptr<ic::FeatureExtractor> extractor_;
    std::vector<float> features_;
    ic::Prediction prediction_;
    bool has_prediction_ = false;
    ic::HogCells hog_;
    ic::Image hog_grey_;  // what HOG measures: the prepared image in grey
    Texture hog_grey_texture_;
    int hog_pixel_x_ = 1;  // the place followed through the HOG pages
    int hog_pixel_y_ = 1;
    int hog_cell_x_ = 0;
    int hog_cell_y_ = 0;
    int hog_block_x_ = 0;
    int hog_block_y_ = 0;
    int hog_hover_bin_ = -1;  // a bar under the mouse lights its pixels up
    Texture hog_dark_texture_;            // the image at half its brightness
    std::vector<float> hog_dark_features_;  // and its HOG, to show they are the same
    ic::HogCells hog_dark_cells_;           // and its squares' numbers before evening out
    int hist_pixel_x_ = 0;  // the pixel followed through the histogram pages
    int hist_pixel_y_ = 0;
    int hist_channel_ = 0;  // the range whose pixels are lit up
    int hist_bin_ = 0;
    std::vector<int> hist_counts_;  // pixels per range, channel after channel
    ic::Image hist_shuffled_;       // the same pixels in random places
    Texture hist_shuffled_texture_;
    std::vector<float> hist_shuffled_features_;
    long long hist_rival_ = -1;  // the dataset image of another class with the closest histogram
    int hist_rival_label_ = -1;
    float hist_rival_distance_ = 0.0f;
    std::vector<float> hist_rival_features_;
    ic::Image hist_rival_image_;
    Texture hist_rival_texture_;
    int raw_row_ = -1;  // the row read out on the raw pixels page; -1 picks the inkiest
    int patch_x_ = 0;  // the 8x8 window shown as numbers
    int patch_y_ = 0;

    Texture input_texture_;
    Texture prepared_texture_;
    Texture gradient_texture_;
    Texture reconstruction_texture_;
    Texture mean_texture_;
    std::vector<std::unique_ptr<Texture>> component_textures_;
    std::vector<float> pca_shares_;  // share of the training images' spread per direction
    float pca_spread_rows_ = 0.0f;   // how many images the shares were measured on
    std::vector<float> pca_errors_;  // rebuilding error with 0..32 directions
    int pca_direction_ = 0;          // the direction worked out by hand
    int pca_used_ = 0;               // directions used to build the image back
    int pca_uploaded_direction_ = -1;
    int pca_uploaded_used_ = -1;
    Texture pca_difference_texture_;  // this image minus the average
    Texture pca_product_texture_;     // difference x direction, pixel by pixel
    // The image built back from the first 0, 1, 4, 8, 16 and 32 directions.
    std::vector<std::unique_ptr<Texture>> pca_steps_textures_;
    std::vector<int> pca_step_counts_;
    // The three largest amounts, and their patterns turned the way the image resembles them.
    std::vector<std::size_t> pca_top_;
    std::vector<std::unique_ptr<Texture>> pca_top_textures_;

    // The training rows' features, see BuildTrainingRows.
    const void* train_rows_model_ = nullptr;
    const void* train_rows_dataset_ = nullptr;
    std::vector<float> train_features_;
    std::vector<int> train_labels_;
    std::vector<std::size_t> train_class_rows_;  // training rows per class, all of them
    bool train_rows_trained_ = false;  // the rows the model trained on, not the whole dataset
    bool train_rows_sampled_ = false;  // only every n-th of them, to bound memory
    std::vector<float> train_spread_;  // standard deviation of every number over those rows

    // Classical classifiers.
    int runner_up_ = -1;
    std::vector<ic::Neighbour> neighbours_;
    std::vector<long long> neighbour_rows_;
    std::vector<bool> neighbour_augmented_;
    std::vector<std::unique_ptr<Texture>> neighbour_textures_;
    std::vector<float> knn_distances_;  // to every stored picture
    std::vector<ic::Neighbour> knn_far_;  // the least alike, for contrast
    std::vector<std::unique_ptr<Texture>> knn_far_textures_;
    Texture knn_difference_texture_;  // where this image and the closest one differ
    // PCA only: the image built back from this image's amounts, then each neighbour's.
    std::vector<std::unique_ptr<Texture>> knn_rebuilt_textures_;
    std::vector<std::unique_ptr<Texture>> centroid_textures_;
    std::vector<float> evidence_;
    std::vector<float> contributions_;
    std::vector<float> linear_scores_;  // sum of weight x value plus bias, per class
    int linear_class_ = 0;              // the class whose weights are shown
    std::size_t linear_feature_ = 0;    // the place worked out by hand
    std::vector<std::unique_ptr<Texture>> linear_class_textures_;  // every class's weights
    std::vector<std::size_t> strongest_;
    Texture evidence_texture_;
    Texture weights_texture_;
    Texture winner_mean_texture_;
    Texture runner_mean_texture_;
    // Naive Bayes.
    std::size_t bayes_feature_ = 0;  // the number followed through the pages
    int bayes_other_ = -1;           // the class the winner is compared with
    Texture bayes_spread_a_texture_;  // how much each pixel varies in the winner's class
    Texture bayes_spread_b_texture_;  // ... and in the other one
    std::vector<ic::TreeStep> path_;
    std::vector<int> votes_;
    int forest_tree_ = 0;
    std::vector<ic::TreeStep> forest_path_;
    std::vector<std::vector<float>> forest_leaves_;  // the leaf shares each tree reached
    std::vector<std::vector<int>> tree_counts_;      // training images per node and class
    int tree_question_ = 0;                          // the question opened on a forest tree
    int tree_first_page_ = 0;                        // the page of the tree's first question

    // Networks.
    std::vector<std::vector<float>> mlp_trace_;
    std::vector<float> mlp_logits_;
    std::vector<std::size_t> mlp_top_neurons_;
    std::vector<std::unique_ptr<Texture>> mlp_neuron_textures_;
    ic::CnnClassifier::Trace cnn_trace_;
    std::vector<float> cnn_logits_;
    std::vector<std::unique_ptr<Texture>> filter_textures_;
    std::vector<std::unique_ptr<Texture>> first_map_textures_;
    std::vector<std::unique_ptr<Texture>> pool_map_textures_;
    std::vector<std::unique_ptr<Texture>> second_map_textures_;
    int example_filter_ = 0;  // the first-layer filter worked through by hand
    int example_x_ = 0;
    int example_y_ = 0;
    int pool_x_ = 0;  // the 2x2 square of the pooling page, in pooled coordinates
    int pool_y_ = 0;
    int second_filter_ = 0;  // the second-layer map taken apart, and the place
    int second_x_ = 0;
    int second_y_ = 0;
    std::size_t mlp_neuron_ = 0;  // the first-layer neuron worked out by hand
    int network_class_ = 0;       // the class whose output sum is worked out

    // A private copy of the model that learns from this one image.
    std::unique_ptr<ic::SingleImageTrainer> trainer_;
    std::vector<ic::BackpropStep> steps_;
    int shown_step_ = 0;
    int textures_for_step_ = -1;
    std::vector<float> target_history_;
    int target_ = 0;
    float rate_scale_ = 0.01f;
    std::vector<std::unique_ptr<Texture>> filter_gradient_textures_;

    // MLP against CNN.
    NetworkComparison comparison_;
    int image_serial_ = 0;  // raised by every Rebuild, so pages can tell the image changed
    int shift_x_ = 4;       // how far the picture is moved, right and down
    int shift_y_ = 0;
    int shift_base_serial_ = -1;
    const void* shift_base_model_ = nullptr;
    int shift_moved_x_ = 1 << 20;
    int shift_moved_y_ = 1 << 20;
    int shift_truth_ = -1;          // the true class, when the dataset knows it
    bool shift_seen_ = false;       // the picture was among the two networks' training images
    int shift_class_mlp_ = -1;      // the class whose probability the curves follow
    int shift_class_cnn_ = -1;
    ic::Image shift_base_;          // the picture prepared as the two networks were trained
    ic::Image shift_moved_;
    Texture shift_base_texture_;
    Texture shift_moved_texture_;
    std::vector<float> shift_curve_mlp_;  // probability of the followed class per sideways shift
    std::vector<float> shift_curve_cnn_;
    std::size_t shift_neuron_ = 0;        // the MLP neuron most active on the unmoved picture
    Texture shift_neuron_texture_;        // its weights over the picture
    std::vector<float> shift_hidden_base_;
    float shift_neuron_base_ = 0.0f;
    float shift_neuron_moved_ = 0.0f;
    float shift_mlp_similarity_ = 0.0f;   // hidden layer, moved picture against unmoved
    int shift_filter_ = 0;                // the CNN filter most active on the unmoved picture
    Texture shift_filter_texture_;
    std::vector<float> shift_maps_base_;  // first-layer maps of the unmoved picture
    Texture shift_map_base_texture_;
    Texture shift_map_moved_texture_;
    float shift_cnn_similarity_ = 0.0f;   // maps of the moved picture against the unmoved, moved too
    ic::Prediction shift_mlp_answer_;
    ic::Prediction shift_cnn_answer_;
};

}  // namespace gui
