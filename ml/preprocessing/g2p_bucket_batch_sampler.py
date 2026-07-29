import random
from torch.utils.data import Sampler

class BucketBatchSampler(Sampler):
    """
    Stochastic bucketing to minimize padding while maintaining randomness.
    Groups similar sequence lengths together but yields the batches in a random order.
    """
    def __init__(self, dataset, batch_size, megabatch_mult=100):
        self.dataset = dataset
        self.batch_size = batch_size
        self.megabatch_size = batch_size * megabatch_mult

        self.lengths = [len(entry["char"]) for entry in self.dataset.data]

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        
        random.shuffle(indices)
        
        megabatches = [
            indices[i : i + self.megabatch_size] 
            for i in range(0, len(indices), self.megabatch_size)
        ]
        
        batches = []
        for mb in megabatches:
            mb.sort(key=lambda idx: self.lengths[idx])
            
            for i in range(0, len(mb), self.batch_size):
                batches.append(mb[i : i + self.batch_size])
                
        # Shuffle batches so epoch progress isn't ordered by length.
        random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size