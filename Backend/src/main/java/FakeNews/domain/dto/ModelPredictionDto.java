package FakeNews.domain.dto;

import java.time.LocalDateTime;

public record ModelPredictionDto(
        Long id,
        Long newsId,
        String modelName,
        String prediction,
        Double confidence,
        LocalDateTime analyzedAt
) {}