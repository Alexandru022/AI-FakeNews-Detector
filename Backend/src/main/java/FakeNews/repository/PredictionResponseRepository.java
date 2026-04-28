package FakeNews.repository;

import FakeNews.entity.PredictionResponse;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;

import java.util.Optional;

@Repository
public interface PredictionResponseRepository extends JpaRepository<PredictionResponse, Long> {
    Optional<PredictionResponse> findByNewsId(Long newsId);
}