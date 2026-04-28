package FakeNews.domain.mapper;

import FakeNews.domain.dto.ModelPredictionDto;
import FakeNews.domain.dto.PredictionResponseDto;
import FakeNews.domain.dto.UrlSubmitDto;
import FakeNews.domain.dto.TextSubmitDto;
import FakeNews.entity.ModelPrediction;
import FakeNews.entity.News;
import FakeNews.entity.PredictionResponse;

import java.time.LocalDateTime;
import java.util.Optional;

public class NewsMapper {
    public static PredictionResponseDto toDto(PredictionResponse entity) {
       return Optional.ofNullable(entity)
               .map(e -> new PredictionResponseDto(
                       e.getId(),
                       e.getNewsId(),
                       e.getPrediction(),
                       e.getConfidence(),
                       e.getExplanation(),
                       e.getTopFeatures(),
                       e.getAnalyzedAt()
               ))
               .orElse(null);
    }
    public static News toEntity (TextSubmitDto textSubmitDto) {
      News news = new News();
      news.setText(textSubmitDto.text());
      news.setStatus("pending");
      news.setCreatedAt(LocalDateTime.now());
      return news;
    }

    public static News toEntity(UrlSubmitDto urlSubmitDto, String scrappedText) {
        News news = new News();
        news.setText(scrappedText);
        news.setStatus("pending");
        news.setSourceUrl(urlSubmitDto.url());
        news.setCreatedAt(LocalDateTime.now());
        return news;
    }

    public static ModelPredictionDto toDto(ModelPrediction entity) {
        return new ModelPredictionDto(
                entity.getId(),
                entity.getNewsId(),
                entity.getModelName(),
                entity.getPrediction(),
                entity.getConfidence(),
                entity.getAnalyzedAt()
        );
    }



}
