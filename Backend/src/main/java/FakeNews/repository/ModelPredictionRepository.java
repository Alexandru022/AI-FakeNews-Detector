package FakeNews.repository;

import FakeNews.entity.ModelPrediction;
import org.springframework.data.jpa.repository.JpaRepository;
import java.util.List;

public interface ModelPredictionRepository extends JpaRepository<ModelPrediction, Long> {
    List<ModelPrediction> findByNewsId(Long newsId);
}