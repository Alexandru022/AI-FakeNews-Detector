package FakeNews.service;
import FakeNews.domain.dto.ModelPredictionDto;
import FakeNews.domain.dto.PredictionResponseDto;
import FakeNews.domain.dto.TextSubmitDto;
import FakeNews.domain.dto.UrlSubmitDto;
import FakeNews.domain.mapper.NewsMapper;
import FakeNews.entity.News;
import FakeNews.repository.ModelPredictionRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import FakeNews.repository.NewsRepository;
import FakeNews.repository.PredictionResponseRepository;

import java.util.List;
import java.util.Optional;

@Service
public class NewsService {

    private final PredictionResponseRepository predictionResponseRepository;

    @Autowired
    private NewsRepository newsRepository;

    @Autowired
    private PredictionResponseRepository predictionRepository;

    @Autowired
    private WebScraperService webScraperService;

    @Autowired
    private final ModelPredictionRepository modelPredictionRepository;

    // Save text news
    public Long saveNews(TextSubmitDto dto) {
        News news = NewsMapper.toEntity(dto);
        News saved = newsRepository.save(news);
        return saved.getId();
    }

    // Save news from URL (with scraping)
    public Long saveNewsFromUrl(UrlSubmitDto dto) {
        String scrapedText = webScraperService.scrapeArticle(dto.url());
        News news = NewsMapper.toEntity(dto, scrapedText);
        News saved = newsRepository.save(news);
        return saved.getId();
    }

    // Get prediction
    public Optional<PredictionResponseDto> getPrediction(Long newsId) {
        return predictionRepository.findByNewsId(newsId)
                .map(NewsMapper::toDto);
    }

    public NewsService(NewsRepository newsRepository,
                       PredictionResponseRepository predictionResponseRepository,
                       ModelPredictionRepository modelPredictionRepository,
                       WebScraperService webScraperService) {
        this.newsRepository = newsRepository;
        this.predictionResponseRepository = predictionResponseRepository;
        this.modelPredictionRepository = modelPredictionRepository;
        this.webScraperService = webScraperService;
    }

    public List<ModelPredictionDto> getModelPredictions(Long newsId) {
        return modelPredictionRepository.findByNewsId(newsId)
                .stream()
                .map(NewsMapper::toDto)
                .toList();
    }

}