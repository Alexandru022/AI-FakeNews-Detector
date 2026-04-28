package FakeNews.controller;

import FakeNews.domain.dto.*;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import FakeNews.service.NewsService;

import java.util.List;
import java.util.Optional;

@RestController
@RequestMapping("/api")
@CrossOrigin("http://localhost:4200")
public class NewsController {

    @Autowired
    private NewsService newsService;

    @PostMapping("/news/text")
    public ResponseEntity<NewsResponseDto> submitText(@RequestBody TextSubmitDto textSubmitDto) {
        Long newsId = newsService.saveNews(textSubmitDto);
        return ResponseEntity.ok(new NewsResponseDto(newsId));
    }

    @PostMapping("/news/url")
    public ResponseEntity<NewsResponseDto> submitUrl(@RequestBody UrlSubmitDto urlSubmitDto) {
        Long newsId = newsService.saveNewsFromUrl(urlSubmitDto);
        return ResponseEntity.ok(new NewsResponseDto(newsId));
    }

    @GetMapping("/news/{newsId}/prediction")
    public ResponseEntity<PredictionResponseDto> getPrediction(@PathVariable Long newsId) {
        Optional<PredictionResponseDto> prediction = newsService.getPrediction(newsId);
        if (prediction.isPresent()) {
            return ResponseEntity.ok(prediction.get());
        }
        return ResponseEntity.notFound().build();
    }

    @GetMapping("/news/{newsId}/models")
    public ResponseEntity<List<ModelPredictionDto>> getModelPredictions(@PathVariable Long newsId) {
        List<ModelPredictionDto> predictions = newsService.getModelPredictions(newsId);
        if (predictions.isEmpty()) {
            return ResponseEntity.notFound().build();
        }
        return ResponseEntity.ok(predictions);
    }
}