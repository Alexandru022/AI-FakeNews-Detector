package FakeNews.domain.dto;

import java.time.LocalDateTime;

public record PredictionResponseDto(
        Long id,
        Long newsId,
        String prediction,
        Double confidence,
        String explanation,
        String topFeatures,
        LocalDateTime analyzedAt
) {}
